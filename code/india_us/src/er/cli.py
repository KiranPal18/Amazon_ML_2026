"""End-to-end lexical plus multilingual E5 submission pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .ann import build_indexes
from .common import source_path
from .embeddings import encode_targets
from .encoder import Encoder, require_cuda
from .hybrid_ann import build_address_indexes
from .hybrid_predict import predict_hybrid
from .hybrid_semantic import E5Encoder, build_banks
from .hybrid_train import train_hybrid


def main() -> None:
    workspace = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description="Lexical + multilingual E5 GPU entity resolution")
    parser.add_argument("stage", choices=("doctor", "embed", "index", "address-index", "bank",
                                           "train", "predict", "all"))
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--dim", type=int, choices=(512,), default=512)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=25,
                        help="Combined lexical FAISS neighbours per target source")
    parser.add_argument("--name-k", type=int, default=16)
    parser.add_argument("--address-k", type=int, default=12)
    parser.add_argument("--nprobe", type=int, default=48)
    parser.add_argument("--fit-rows", type=int, default=50_000)
    parser.add_argument("--validation-rows", type=int, default=10_000)
    parser.add_argument("--e5-batch-size", type=int, default=32)
    parser.add_argument("--inference-batch-size", type=int, default=1024,
                        help="Source 1 rows processed together during prediction")
    parser.add_argument("--country", type=str,
                        help="For predict only: recompute this country and reuse valid results for the others")
    parser.add_argument("--e5-max-length", type=int, default=128)
    parser.add_argument("--e5-sample-rate", type=float, default=0.25)
    parser.add_argument("--e5-query-rate", type=float, default=1.0)
    parser.add_argument("--e5-top-k", type=int, default=24)
    parser.add_argument("--e5-nprobe", type=int, default=32)
    parser.add_argument("--max-candidates-per-source", type=int, default=48)
    args = parser.parse_args()
    for option in ("batch_size", "top_k", "name_k", "address_k", "nprobe",
                   "fit_rows", "validation_rows", "e5_batch_size",
                   "inference_batch_size", "e5_top_k", "e5_nprobe",
                   "max_candidates_per_source"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be positive")
    if not 0 < args.e5_sample_rate <= 1:
        parser.error("--e5-sample-rate must lie in (0, 1]")
    if not 0 <= args.e5_query_rate <= 1:
        parser.error("--e5-query-rate must lie in [0, 1]")
    if args.e5_max_length < 16:
        parser.error("--e5-max-length must be at least 16")
    if args.country and args.stage != "predict":
        parser.error("--country can only be used with the predict stage")

    root = args.workspace.resolve()
    data_dir = root / "Data" / "student_resource" / "dataset"
    lexical_dir = root / "artifacts" / "entity_resolution_fast"
    artifact_dir = root / "artifacts" / "entity_resolution_e5_base"
    output_dir = root / "output"
    print(f"Workspace: {root}\nLexical artifacts: {lexical_dir}"
          f"\nE5 artifacts: {artifact_dir}\nOutput: {output_dir}", flush=True)
    if args.stage == "doctor":
        require_cuda()
        truth_path = data_dir / "train" / "train_ground_truth.tsv"
        if not truth_path.is_file():
            raise FileNotFoundError(truth_path)
        for split in ("train", "test"):
            for source in (1, 2, 3):
                path = source_path(data_dir, split, source)
                if not path.is_file():
                    raise FileNotFoundError(path)
        print("CUDA and all required input files are available", flush=True)
        return

    lexical_encoder = Encoder(lexical_dir / "model_cache", dim=args.dim,
                              batch_size=args.batch_size)
    e5_encoder = E5Encoder(
        batch_size=args.e5_batch_size,
        max_length=args.e5_max_length,
        cache_dir=artifact_dir / "model_cache",
    )
    common_options = dict(
        top_k=args.top_k, name_k=args.name_k, address_k=args.address_k,
        nprobe=args.nprobe, e5_top_k=args.e5_top_k,
        e5_sample_rate=args.e5_sample_rate,
        e5_query_rate=args.e5_query_rate, e5_nprobe=args.e5_nprobe,
        max_candidates_per_source=args.max_candidates_per_source,
    )
    if args.stage == "embed":
        encode_targets(data_dir, args.split, lexical_dir, lexical_encoder)
    elif args.stage == "index":
        build_indexes(data_dir, args.split, lexical_dir, args.dim, args.nprobe)
    elif args.stage == "address-index":
        build_address_indexes(data_dir, args.split, lexical_dir, artifact_dir,
                              dim=args.dim, nprobe=args.nprobe)
    elif args.stage == "bank":
        require_cuda()
        build_banks(data_dir, args.split, artifact_dir, e5_encoder,
                    sample_rate=args.e5_sample_rate)
        e5_encoder.close()
    elif args.stage == "train":
        train_hybrid(data_dir, lexical_dir, artifact_dir,
                     lexical_encoder, e5_encoder, fit_rows=args.fit_rows,
                     val_rows=args.validation_rows, **common_options)
    elif args.stage == "predict":
        predict_hybrid(data_dir, lexical_dir, artifact_dir, output_dir,
                       lexical_encoder, e5_encoder,
                       inference_batch_size=args.inference_batch_size,
                       country_filter={args.country} if args.country else None,
                       **common_options)
    elif args.stage == "all":
        require_cuda()
        encode_targets(data_dir, "train", lexical_dir, lexical_encoder)
        build_indexes(data_dir, "train", lexical_dir, args.dim, args.nprobe)
        build_address_indexes(data_dir, "train", lexical_dir, artifact_dir,
                              dim=args.dim, nprobe=args.nprobe)
        build_banks(data_dir, "train", artifact_dir, e5_encoder,
                    sample_rate=args.e5_sample_rate)
        train_hybrid(data_dir, lexical_dir, artifact_dir,
                     lexical_encoder, e5_encoder, fit_rows=args.fit_rows,
                     val_rows=args.validation_rows, **common_options)
        encode_targets(data_dir, "test", lexical_dir, lexical_encoder)
        build_indexes(data_dir, "test", lexical_dir, args.dim, args.nprobe)
        build_address_indexes(data_dir, "test", lexical_dir, artifact_dir,
                              dim=args.dim, nprobe=args.nprobe)
        build_banks(data_dir, "test", artifact_dir, e5_encoder,
                    sample_rate=args.e5_sample_rate)
        predict_hybrid(data_dir, lexical_dir, artifact_dir, output_dir,
                       lexical_encoder, e5_encoder,
                       inference_batch_size=args.inference_batch_size,
                       **common_options)
        validator = root / "Data" / "student_resource" / "utils" / "validate_submission.py"
        subprocess.run((sys.executable, str(validator), "--matching",
                        str(output_dir / "matching_results.tsv"), "--candidate",
                        str(output_dir / "candidate_pairs.tsv"), "--test-dir",
                        str(data_dir / "test")), check=True)


if __name__ == "__main__":
    main()
