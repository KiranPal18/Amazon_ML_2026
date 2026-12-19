"""Train the multilingual E5 pair classifier and tune row-wise macro F0.5."""

from __future__ import annotations

import gc
import json
from collections import defaultdict
from pathlib import Path

import cupy as cp
import numpy as np
import xgboost as xgb

from .common import Record, read_truth, write_json
from .encoder import Encoder, require_cuda
from .hybrid_features import (FEATURE_NAMES, PIPELINE_VERSION,
                              HybridCountryRetriever, feature_code_signature)
from .hybrid_semantic import MODEL_ID, MODEL_REVISION, E5Encoder
from .train import _evaluate, sample_queries
from .validation_metrics import ValidationMetricsCallback, evaluate_validation


def train_hybrid(data_dir: Path, lexical_dir: Path, artifact_dir: Path,
                 lexical_encoder: Encoder, e5_encoder: E5Encoder, *,
                 fit_rows: int = 50_000, val_rows: int = 10_000,
                 top_k: int = 25, name_k: int = 16, address_k: int = 12,
                 nprobe: int = 48, e5_top_k: int = 24,
                 e5_sample_rate: float = 0.25,
                 e5_query_rate: float = 1.0,
                 e5_nprobe: int = 32,
                 max_candidates_per_source: int = 48,
                 seed: int = 43) -> dict:
    require_cuda()
    fit, val = sample_queries(data_dir, fit_rows, val_rows, seed)
    selected = {row.entity_id for row in fit + val}
    truth = read_truth(data_dir, selected)
    fit_ids = {row.entity_id for row in fit}
    by_country: dict[str, list[Record]] = defaultdict(list)
    for row in fit + val:
        by_country[row.country].append(row)

    fit_features: list[np.ndarray] = []
    fit_labels: list[np.ndarray] = []
    val_features: list[np.ndarray] = []
    val_labels: list[np.ndarray] = []
    val_ids: list[list[str]] = []
    val_truth: list[set[str]] = []
    val_offsets = [0]
    lexical_hits = 0
    combined_hits = 0
    truth_count = 0
    e5_query_count = 0

    for country, rows in sorted(by_country.items()):
        print(f"Hybrid training candidates for {country}: {len(rows):,}", flush=True)
        retriever = HybridCountryRetriever(
            data_dir, "train", lexical_dir, artifact_dir, country,
            lexical_encoder.dim, top_k=top_k, name_k=name_k,
            address_k=address_k, nprobe=nprobe,
            e5_sample_rate=e5_sample_rate,
            e5_max_length=e5_encoder.max_length,
            e5_nprobe=e5_nprobe,
        )
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            lexical_vectors = lexical_encoder.encode(batch, queries=True)
            candidates = retriever.lexical(batch, lexical_vectors)
            for i, row in enumerate(batch):
                if row.entity_id not in fit_ids:
                    lexical_ids = {
                        retriever.records[source][ordinal].entity_id
                        for source, ordinal in candidates[i]
                    }
                    lexical_hits += len(lexical_ids & truth[row.entity_id])

            selected_indices = [i for i, row in enumerate(batch)
                                if retriever.needs_e5(row, e5_query_rate)]
            e5_queries: dict[int, np.ndarray] = {}
            if selected_indices:
                semantic_vectors = e5_encoder.encode(
                    [batch[i] for i in selected_indices], query=True
                )
                e5_queries = {
                    i: semantic_vectors[j] for j, i in enumerate(selected_indices)
                }
                e5_query_count += len(selected_indices)
                retriever.add_e5(candidates, e5_queries, top_k=e5_top_k)

            # Keep the same bounded, rank-fused candidate set for validation,
            # training negatives, and test inference.
            retriever.prune(candidates, max_candidates_per_source)

            for i, row in enumerate(batch):
                if row.entity_id not in fit_ids:
                    candidate_ids = {
                        retriever.records[source][ordinal].entity_id
                        for source, ordinal in candidates[i]
                    }
                    combined_hits += len(candidate_ids & truth[row.entity_id])
                    truth_count += len(truth[row.entity_id])
            # Ground-truth injection is strictly confined to classifier fitting.
            retriever.add_fit_truth(candidates, batch, truth, fit_ids)
            ids, matrix, offsets = retriever.materialize(
                batch, lexical_vectors, candidates, e5_queries
            )
            for i, row in enumerate(batch):
                part = matrix[offsets[i]:offsets[i + 1]]
                labels = np.fromiter(
                    (target_id in truth[row.entity_id] for target_id in ids[i]),
                    dtype=np.uint8, count=len(ids[i]),
                )
                if row.entity_id in fit_ids:
                    if len(part):
                        fit_features.append(part)
                        fit_labels.append(labels)
                else:
                    if len(part):
                        val_features.append(part)
                        val_labels.append(labels)
                    val_ids.append(ids[i])
                    val_truth.append(truth[row.entity_id])
                    val_offsets.append(val_offsets[-1] + len(ids[i]))
            if (start + len(batch)) % 4096 < 128:
                print(f"{country}: {start + len(batch):,}/{len(rows):,} queries", flush=True)
        del retriever
        gc.collect()

    e5_encoder.close()
    x_fit = np.concatenate(fit_features)
    y_fit = np.concatenate(fit_labels)
    x_val = np.concatenate(val_features)
    y_val = np.concatenate(val_labels)
    if x_fit.shape[1] != len(FEATURE_NAMES) or x_val.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError("Hybrid feature dimension mismatch")
    if len(x_fit) != len(y_fit) or len(x_val) != len(y_val):
        raise RuntimeError("Hybrid feature and label count mismatch")
    if int(y_fit.sum()) < 100 or int(y_val.sum()) < 10:
        raise RuntimeError("Too few positives for meaningful training")
    print(f"Training hybrid XGBoost on CUDA: {len(y_fit):,} pairs", flush=True)
    checkpoint = ValidationMetricsCallback(
        x_val, val_truth, val_ids, val_offsets, interval=50, threshold=0.5
    )
    model = xgb.XGBClassifier(
        objective="binary:logistic", n_estimators=600, max_depth=7,
        learning_rate=0.06, subsample=0.85, colsample_bytree=0.9,
        min_child_weight=8, reg_lambda=5, tree_method="hist", device="cuda",
        eval_metric="logloss", early_stopping_rounds=35,
        random_state=seed, n_jobs=8, callbacks=[checkpoint],
    )
    model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=50)
    config = json.loads(model.get_booster().save_config())
    actual_device = config["learner"]["generic_param"]["device"]
    if not actual_device.startswith("cuda"):
        raise RuntimeError(f"Hybrid XGBoost unexpectedly trained on {actual_device}")
    probabilities = cp.asnumpy(model.predict_proba(cp.asarray(x_val))[:, 1])
    grid = np.unique(np.r_[np.linspace(0.02, 0.99, 98), 0.995, 0.999])
    threshold, macro_f05 = max(
        ((float(t), _evaluate(probabilities, val_truth, val_ids,
                              val_offsets, float(t))) for t in grid),
        key=lambda item: item[1],
    )
    metrics = evaluate_validation(probabilities, val_truth, val_ids,
                                  val_offsets, threshold)
    macro_f05 = metrics.macro_f05
    print(
        f"Final validation best_round={model.best_iteration + 1} "
        f"threshold={threshold:.3f} "
        f"macro_precision={metrics.macro_precision:.4f} "
        f"macro_recall={metrics.macro_recall:.4f} "
        f"macro_f05={metrics.macro_f05:.4f} "
        f"pair_precision={metrics.pair_precision:.4f} "
        f"pair_recall={metrics.pair_recall:.4f}",
        flush=True,
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "pair_model.json"
    model.save_model(model_path)
    report = {
        "pipeline_version": PIPELINE_VERSION,
        "feature_code_signature": feature_code_signature(),
        "model": str(model_path), "feature_names": FEATURE_NAMES,
        "lexical_dimension": lexical_encoder.dim,
        "e5_model": MODEL_ID, "e5_model_revision": MODEL_REVISION,
        "e5_dimension": e5_encoder.dim,
        "e5_max_length": e5_encoder.max_length,
        "e5_sample_rate": e5_sample_rate,
        "e5_query_rate": e5_query_rate,
        "e5_top_k": e5_top_k, "e5_nprobe": e5_nprobe,
        "top_k_per_source": top_k, "name_k": name_k,
        "address_k": address_k, "nprobe": nprobe,
        "max_candidates_per_source": max_candidates_per_source,
        "fit_rows": len(fit), "validation_rows": len(val),
        "fit_pairs": len(y_fit), "validation_pairs": len(y_val),
        "e5_queries": e5_query_count,
        "lexical_candidate_recall": lexical_hits / truth_count if truth_count else 0.0,
        "combined_candidate_recall": combined_hits / truth_count if truth_count else 0.0,
        "threshold": threshold, "macro_f05": macro_f05,
        "validation_metrics": metrics.to_dict(),
        "validation_checkpoints": checkpoint.history,
        "checkpoint_threshold": 0.5, "checkpoint_interval_rounds": 50,
        "xgboost_device": actual_device, "best_iteration": model.best_iteration,
    }
    baseline_path = lexical_dir / "training_report.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if (baseline.get("fit_rows") == len(fit)
                and baseline.get("validation_rows") == len(val)
                and baseline.get("dimension") == lexical_encoder.dim
                and "macro_f05" in baseline):
            report["previous_local_macro_f05"] = float(baseline["macro_f05"])
            report["local_macro_f05_change"] = macro_f05 - float(baseline["macro_f05"])
    small_report_path = artifact_dir.parent / "entity_resolution_e5" / "training_report.json"
    if small_report_path.exists():
        small_report = json.loads(small_report_path.read_text(encoding="utf-8"))
        if (small_report.get("e5_model") == "intfloat/multilingual-e5-small"
                and small_report.get("fit_rows") == len(fit)
                and small_report.get("validation_rows") == len(val)
                and tuple(small_report.get("feature_names", ())) == FEATURE_NAMES
                and "macro_f05" in small_report):
            previous_score = float(small_report["macro_f05"])
            report["previous_e5_small_macro_f05"] = previous_score
            report["macro_f05_change_vs_e5_small"] = macro_f05 - previous_score
    write_json(artifact_dir / "training_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report
