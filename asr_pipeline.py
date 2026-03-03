"""
Transformer-based Automatic Speech Recognition (ASR) Pipeline
Uses pre-trained Wav2Vec2 with CTC loss fine-tuning
"""

import os
import time
import torch
import librosa
import numpy as np
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Union

from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset

import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────

@dataclass
class ASRConfig:
    model_name: str = "facebook/wav2vec2-base-960h"
    sampling_rate: int = 16_000
    max_duration: float = 10.0
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_train_epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.005
    output_dir: str = "./models/wav2vec2-finetuned"
    fp16: bool = torch.cuda.is_available()
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────
#  Audio Preprocessor
# ─────────────────────────────────────────────

class AudioPreprocessor:
    def __init__(self, config: ASRConfig):
        self.config = config
        self.processor = Wav2Vec2Processor.from_pretrained(config.model_name)

    def load_audio(self, filepath: str) -> np.ndarray:
        audio, sr = librosa.load(filepath, sr=None)
        if sr != self.config.sampling_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.config.sampling_rate)
        audio, _ = librosa.effects.trim(audio, top_db=20)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        return audio

    def preprocess_for_inference(self, audio: np.ndarray) -> Dict:
        return self.processor(
            audio,
            sampling_rate=self.config.sampling_rate,
            return_tensors="pt",
            padding=True,
        )

    def augment_audio(self, audio: np.ndarray) -> np.ndarray:
        if np.random.random() < 0.3:
            noise_amp = 0.005 * np.random.uniform()
            audio = audio + noise_amp * np.random.randn(len(audio))
        if np.random.random() < 0.2:
            rate = np.random.uniform(0.9, 1.1)
            audio = librosa.effects.time_stretch(audio, rate=rate)
        if np.random.random() < 0.2:
            steps = np.random.uniform(-1.5, 1.5)
            audio = librosa.effects.pitch_shift(
                audio, sr=self.config.sampling_rate, n_steps=steps
            )
        return audio.astype(np.float32)


# ─────────────────────────────────────────────
#  CTC Data Collator
# ─────────────────────────────────────────────

@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.pad(
            input_features, padding=self.padding, return_tensors="pt"
        )
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(
                label_features, padding=self.padding, return_tensors="pt"
            )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch


# ─────────────────────────────────────────────
#  ASR Model
# ─────────────────────────────────────────────

class Wav2Vec2ASR:
    """End-to-end ASR: Wav2Vec2 + CTC head."""

    def __init__(self, config: ASRConfig):
        self.config = config
        self.device = torch.device(config.device)
        print(f"[ASR] Loading: {config.model_name} | Device: {self.device}")

        self.processor = Wav2Vec2Processor.from_pretrained(config.model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            config.model_name,
            ctc_loss_reduction="mean",
            pad_token_id=self.processor.tokenizer.pad_token_id,
        ).to(self.device)

        self.preprocessor = AudioPreprocessor(config)
        print(f"[ASR] Parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def freeze_feature_encoder(self):
        """Freeze CNN layers — fine-tune only transformer blocks."""
        self.model.freeze_feature_encoder()
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"[ASR] Trainable: {trainable:,}/{total:,} ({100*trainable/total:.1f}%)")

    @torch.no_grad()
    def transcribe(self, audio_input: Union[str, np.ndarray]) -> Dict[str, Any]:
        """Transcribe audio → text + latency metrics."""
        self.model.eval()
        t0 = time.perf_counter()

        audio = self.preprocessor.load_audio(audio_input) \
            if isinstance(audio_input, str) else audio_input

        inputs = self.preprocessor.preprocess_for_inference(audio)
        input_values = inputs.input_values.to(self.device)

        t_model = time.perf_counter()
        logits = self.model(input_values).logits
        t_model_end = time.perf_counter()

        predicted_ids = torch.argmax(logits, dim=-1)
        transcript = self.processor.batch_decode(predicted_ids)[0]

        t_total = time.perf_counter() - t0
        audio_dur = len(audio) / self.config.sampling_rate

        return {
            "transcript": transcript.lower().strip(),
            "audio_duration_s": round(audio_dur, 3),
            "inference_time_s": round(t_total, 3),
            "model_forward_ms": round((t_model_end - t_model) * 1000, 1),
            "real_time_factor": round(t_total / audio_dur, 4),
        }

    @torch.no_grad()
    def transcribe_batch(self, audio_inputs: List[np.ndarray]) -> List[str]:
        """Batch transcription for throughput."""
        self.model.eval()
        inputs = self.processor(
            audio_inputs, sampling_rate=self.config.sampling_rate,
            return_tensors="pt", padding=True,
        )
        logits = self.model(inputs.input_values.to(self.device)).logits
        return self.processor.batch_decode(torch.argmax(logits, dim=-1))

    def save(self, path: str):
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        print(f"[ASR] Saved to {path}")

    @classmethod
    def load(cls, path: str, config: Optional[ASRConfig] = None):
        config = config or ASRConfig(model_name=path)
        instance = cls.__new__(cls)
        instance.config = config
        instance.device = torch.device(config.device)
        instance.processor = Wav2Vec2Processor.from_pretrained(path)
        instance.model = Wav2Vec2ForCTC.from_pretrained(path).to(instance.device)
        instance.preprocessor = AudioPreprocessor(config)
        return instance
