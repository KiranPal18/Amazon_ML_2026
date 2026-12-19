"""Fit the GPU pair model and calibrate official row-wise macro F0.5."""

from __future__ import annotations

import gc
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import cupy as cp
import xgboost as xgb

from .common import Record, read_records, read_truth, source_path, write_json
from .encoder import Encoder, require_cuda
from .features import CountryRetriever, FEATURE_NAMES


def sample_queries(data_dir: Path, fit_rows: int, val_rows: int,
                   seed: int) -> tuple[list[Record], list[Record]]:
    total = fit_rows + val_rows
    rng = random.Random(seed)
    reservoir: list[Record] = []
    for seen, row in enumerate(read_records(source_path(data_dir, "train", 1))):
        if seen < total:
            reservoir.append(row)
        else:
            replacement = rng.randrange(seen + 1)
            if replacement < total:
                reservoir[replacement] = row
    if len(reservoir) < total:
        raise ValueError("Training data contains fewer rows than the requested sample")
    rng.shuffle(reservoir)
    return reservoir[:fit_rows], reservoir[fit_rows:]


def _evaluate(scores: np.ndarray, truth: list[set[str]],
              ids: list[list[str]], offsets: list[int], threshold: float) -> float:
    total = 0.0
    for row, actual in enumerate(truth):
        predicted = [candidate for candidate, score in
                     zip(ids[row], scores[offsets[row]:offsets[row + 1]])
                     if score >= threshold]
        if not actual:
            total += float(not predicted)
        elif predicted:
            tp = sum(candidate in actual for candidate in predicted)
            total += 1.25 * tp / (len(predicted) + 0.25 * len(actual))
    return total / len(truth)


def train(data_dir: Path, artifact_dir: Path, encoder: Encoder,
          *, fit_rows: int = 20_000, val_rows: int = 5_000,
          top_k: int = 25, nprobe: int = 48, seed: int = 43) -> dict:
    require_cuda()
    fit, val = sample_queries(data_dir, fit_rows, val_rows, seed)
    selected = {r.entity_id for r in fit + val}
    truth = read_truth(data_dir, selected)
    fit_ids = {r.entity_id for r in fit}
    by_country: dict[str, list[Record]] = defaultdict(list)
    for row in fit + val:
        by_country[row.country].append(row)

    features_fit: list[np.ndarray] = []
    labels_fit: list[np.ndarray] = []
    features_val: list[np.ndarray] = []
    labels_val: list[np.ndarray] = []
    val_ids: list[list[str]] = []
    val_truth: list[set[str]] = []
    val_offsets = [0]
    candidate_hits = 0
    candidate_truth = 0
    for country, rows in sorted(by_country.items()):
        print(f"Training candidates for {country}: {len(rows):,} queries", flush=True)
        retriever = CountryRetriever(data_dir, "train", artifact_dir, country,
                                     encoder.dim, top_k=top_k, nprobe=nprobe)
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            vectors = encoder.encode(batch, queries=True)
            # Gold injection is permitted only for fitting, never validation.
            injected = {r.entity_id: truth[r.entity_id] for r in batch
                        if r.entity_id in fit_ids}
            ids, matrix, offsets = retriever.candidates(batch, vectors, gold=injected)
            for i, row in enumerate(batch):
                part = matrix[offsets[i]:offsets[i + 1]]
                labels = np.fromiter((candidate in truth[row.entity_id] for candidate in ids[i]),
                                     dtype=np.uint8, count=len(ids[i]))
                if row.entity_id in fit_ids:
                    if len(part):
                        features_fit.append(part)
                        labels_fit.append(labels)
                else:
                    if len(part):
                        features_val.append(part)
                        labels_val.append(labels)
                    val_ids.append(ids[i])
                    val_truth.append(truth[row.entity_id])
                    val_offsets.append(val_offsets[-1] + len(ids[i]))
                    candidate_hits += int(labels.sum())
                    candidate_truth += len(truth[row.entity_id])
            if (start + len(batch)) % 4096 < 128:
                print(f"{country}: {start + len(batch):,}/{len(rows):,} query candidates", flush=True)
        del retriever
        gc.collect()

    x_fit = np.concatenate(features_fit)
    y_fit = np.concatenate(labels_fit)
    x_val = np.concatenate(features_val)
    y_val = np.concatenate(labels_val)
    if len(x_fit) != len(y_fit) or len(x_val) != len(y_val):
        raise RuntimeError("Feature and label count mismatch")
    if y_fit.sum() < 100 or y_val.sum() < 10:
        raise RuntimeError("Too few positive labels for meaningful training")
    print(f"Fitting XGBoost on CUDA: {len(y_fit):,} pairs, {int(y_fit.sum()):,} positive", flush=True)
    model = xgb.XGBClassifier(
        objective="binary:logistic", n_estimators=600, max_depth=7,
        learning_rate=0.06, subsample=0.85, colsample_bytree=0.9,
        min_child_weight=8, reg_lambda=5, tree_method="hist", device="cuda",
        eval_metric="logloss", early_stopping_rounds=35,
        random_state=seed, n_jobs=8,
    )
    model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=50)
    config = json.loads(model.get_booster().save_config())
    actual_device = config["learner"]["generic_param"]["device"]
    if not actual_device.startswith("cuda"):
        raise RuntimeError(f"XGBoost unexpectedly trained on {actual_device}")
    scores = cp.asnumpy(model.predict_proba(cp.asarray(x_val))[:, 1])
    grid = np.unique(np.r_[np.linspace(0.05, 0.99, 95), 0.995, 0.999])
    scored = [(float(t), _evaluate(scores, val_truth, val_ids, val_offsets, float(t)))
              for t in grid]
    threshold, macro_f05 = max(scored, key=lambda item: item[1])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "pair_model.json"
    model.save_model(model_path)
    report = {
        "model": str(model_path), "feature_names": FEATURE_NAMES,
        "dimension": encoder.dim, "top_k_per_source": top_k,
        "nprobe": nprobe, "fit_rows": len(fit), "validation_rows": len(val),
        "fit_pairs": len(y_fit), "validation_pairs": len(y_val),
        "candidate_recall": candidate_hits / candidate_truth if candidate_truth else 0.0,
        "threshold": threshold, "macro_f05": macro_f05,
        "xgboost_device": actual_device, "best_iteration": model.best_iteration,
    }
    write_json(artifact_dir / "training_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
