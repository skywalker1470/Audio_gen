"""
WER (Word Error Rate) Evaluation Utilities
Includes WER, CER, and detailed error analysis
"""

import re
import numpy as np
from typing import List, Dict
from dataclasses import dataclass


@dataclass
class WERResult:
    wer: float
    cer: float
    substitutions: int
    deletions: int
    insertions: int
    total_words: int
    total_chars: int
    correct_words: int


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation for fair comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s']", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _edit_distance(a: list, b: list) -> int:
    """Levenshtein distance without external deps."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Standard Word Error Rate: (S+D+I) / N"""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    return _edit_distance(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate."""
    ref_chars = list(normalize_text(reference).replace(" ", ""))
    hyp_chars = list(normalize_text(hypothesis).replace(" ", ""))
    if len(ref_chars) == 0:
        return 0.0 if len(hyp_chars) == 0 else 1.0
    return _edit_distance(ref_chars, hyp_chars) / len(ref_chars)


def detailed_wer(reference: str, hypothesis: str) -> WERResult:
    """Compute WER with substitution/deletion/insertion breakdown."""
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    N, M = len(ref), len(hyp)

    # DP: store (S, D, I) counts
    dp = [[(0, 0, 0)] * (M + 1) for _ in range(N + 1)]
    for i in range(1, N + 1):
        dp[i][0] = (0, i, 0)
    for j in range(1, M + 1):
        dp[0][j] = (0, 0, j)

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                s = (dp[i-1][j-1][0]+1, dp[i-1][j-1][1], dp[i-1][j-1][2])
                d = (dp[i-1][j][0], dp[i-1][j][1]+1, dp[i-1][j][2])
                ins = (dp[i][j-1][0], dp[i][j-1][1], dp[i][j-1][2]+1)
                dp[i][j] = min([s, d, ins], key=lambda x: sum(x))

    s_count, d_count, i_count = dp[N][M]
    total_errors = s_count + d_count + i_count
    wer_val = total_errors / max(N, 1)
    cer_val = compute_cer(reference, hypothesis)

    return WERResult(
        wer=round(wer_val, 4),
        cer=round(cer_val, 4),
        substitutions=s_count,
        deletions=d_count,
        insertions=i_count,
        total_words=N,
        total_chars=len(normalize_text(reference).replace(" ", "")),
        correct_words=N - s_count - d_count,
    )


def evaluate_dataset(
    references: List[str],
    hypotheses: List[str],
    verbose: bool = True,
) -> Dict:
    """Evaluate WER/CER across an entire dataset."""
    assert len(references) == len(hypotheses), "Length mismatch"
    results = [detailed_wer(r, h) for r, h in zip(references, hypotheses)]

    total_words = sum(r.total_words for r in results)
    total_subs  = sum(r.substitutions for r in results)
    total_dels  = sum(r.deletions for r in results)
    total_ins   = sum(r.insertions for r in results)
    total_errors = total_subs + total_dels + total_ins

    per_wer = [r.wer for r in results]
    per_cer = [r.cer for r in results]

    stats = {
        "aggregate_wer": round(total_errors / max(total_words, 1), 4),
        "mean_wer":   round(float(np.mean(per_wer)), 4),
        "median_wer": round(float(np.median(per_wer)), 4),
        "std_wer":    round(float(np.std(per_wer)), 4),
        "mean_cer":   round(float(np.mean(per_cer)), 4),
        "total_words": total_words,
        "substitutions": total_subs,
        "deletions": total_dels,
        "insertions": total_ins,
        "total_errors": total_errors,
        "samples": len(results),
    }

    if verbose:
        print("\n" + "=" * 55)
        print("  ASR EVALUATION RESULTS")
        print("=" * 55)
        print(f"  Samples           : {stats['samples']}")
        print(f"  Total words       : {total_words}")
        print(f"  ─────────────────────────────────────────────")
        print(f"  Aggregate WER     : {stats['aggregate_wer']*100:.2f}%")
        print(f"  Mean WER          : {stats['mean_wer']*100:.2f}%")
        print(f"  Median WER        : {stats['median_wer']*100:.2f}%")
        print(f"  Std WER           : {stats['std_wer']*100:.2f}%")
        print(f"  Mean CER          : {stats['mean_cer']*100:.2f}%")
        print(f"  ─────────────────────────────────────────────")
        print(f"  Substitutions     : {total_subs}")
        print(f"  Deletions         : {total_dels}")
        print(f"  Insertions        : {total_ins}")
        print("=" * 55 + "\n")

    return stats
