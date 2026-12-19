"""Validation metrics for the challenge's row-wise entity matching task."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cupy as cp
import numpy as np
import xgboost as xgb


@dataclass(frozen=True)
class ValidationMetrics:
    # Macro values average one score per Source 1 row. A correct empty row
    # receives 1 for precision, recall, and F0.5, as in the challenge F0.5.
    macro_precision: float
    macro_recall: float
    macro_f05: float
    # Pair values pool matches across rows; they do not credit empty rows.
    pair_precision: float
    pair_recall: float
    pair_f05: float
    true_positives: int
    predicted_matches: int
    true_matches: int
    correct_singletons: int
    singleton_rows: int
    rows: int

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_validation(scores: np.ndarray, truth: list[set[str]],
                        ids: list[list[str]], offsets: list[int],
                        threshold: float) -> ValidationMetrics:
    """Score every validation Source 1 row, including missed candidates."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Validation threshold must lie in [0, 1]")
    if not truth or len(ids) != len(truth) or len(offsets) != len(truth) + 1:
        raise ValueError("Validation rows, candidate IDs, and offsets disagree")
    if offsets[0] != 0 or offsets[-1] != len(scores):
        raise ValueError("Validation score count does not match offsets")

    precision_sum = recall_sum = f05_sum = 0.0
    total_tp = total_predicted = total_truth = 0
    correct_singletons = singleton_rows = 0
    for row, actual in enumerate(truth):
        start, end = offsets[row], offsets[row + 1]
        if end < start or end - start != len(ids[row]):
            raise ValueError(f"Invalid validation candidate offsets for row {row}")
        predicted = [candidate for candidate, score in
                     zip(ids[row], scores[start:end]) if score >= threshold]
        n_predicted = len(predicted)
        n_actual = len(actual)
        tp = sum(candidate in actual for candidate in predicted)
        total_tp += tp
        total_predicted += n_predicted
        total_truth += n_actual

        if n_actual == 0:
            singleton_rows += 1
            if n_predicted == 0:
                correct_singletons += 1
                precision_sum += 1.0
                recall_sum += 1.0
                f05_sum += 1.0
        else:
            if n_predicted:
                precision_sum += tp / n_predicted
                f05_sum += 1.25 * tp / (n_predicted + 0.25 * n_actual)
            recall_sum += tp / n_actual

    n_rows = len(truth)
    pair_f05_denominator = total_predicted + 0.25 * total_truth
    return ValidationMetrics(
        macro_precision=precision_sum / n_rows,
        macro_recall=recall_sum / n_rows,
        macro_f05=f05_sum / n_rows,
        pair_precision=total_tp / total_predicted if total_predicted else 0.0,
        pair_recall=total_tp / total_truth if total_truth else 0.0,
        pair_f05=(1.25 * total_tp / pair_f05_denominator
                  if pair_f05_denominator else 0.0),
        true_positives=total_tp,
        predicted_matches=total_predicted,
        true_matches=total_truth,
        correct_singletons=correct_singletons,
        singleton_rows=singleton_rows,
        rows=n_rows,
    )


class ValidationMetricsCallback(xgb.callback.TrainingCallback):
    """Print full validation metrics every ``interval`` boosting rounds."""

    def __init__(self, features: np.ndarray, truth: list[set[str]],
                 ids: list[list[str]], offsets: list[int], *,
                 interval: int = 50, threshold: float = 0.5) -> None:
        super().__init__()
        if interval < 1:
            raise ValueError("Checkpoint interval must be positive")
        self.features = cp.asarray(features)
        self.truth = truth
        self.ids = ids
        self.offsets = offsets
        self.interval = interval
        self.threshold = threshold
        self.history: list[dict] = []

    def after_iteration(self, model: xgb.Booster, epoch: int,
                        evals_log: xgb.callback.TrainingCallback.EvalsLog) -> bool:
        round_number = epoch + 1
        if round_number % self.interval:
            return False
        scores = cp.asnumpy(model.inplace_predict(
            self.features, iteration_range=(0, round_number)
        ))
        metrics = evaluate_validation(scores, self.truth, self.ids,
                                      self.offsets, self.threshold)
        self.history.append({"round": round_number, "threshold": self.threshold,
                             **metrics.to_dict()})
        print(
            f"Validation checkpoint round={round_number} "
            f"threshold={self.threshold:.3f} "
            f"macro_precision={metrics.macro_precision:.4f} "
            f"macro_recall={metrics.macro_recall:.4f} "
            f"macro_f05={metrics.macro_f05:.4f} "
            f"pair_precision={metrics.pair_precision:.4f} "
            f"pair_recall={metrics.pair_recall:.4f}",
            flush=True,
        )
        return False
