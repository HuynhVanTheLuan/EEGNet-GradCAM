"""Prepare train-only normalization and window counts for locked CHB-MIT folds."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.reproducibility import environment_metadata  # noqa: E402
from src.preprocessing.window_pipeline import (  # noqa: E402
    fold_ica, load_project, make_loaders, prepare_stats, project_records,
    split_records, summarize, window_settings,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed/chbmit_preprocessing")
    parser.add_argument("--inventory", type=Path, default=ROOT / "outputs/chbmit_quality/kiem_ke_ban_ghi.csv")
    parser.add_argument("--annotations", type=Path, default=ROOT / "outputs/chbmit_quality/nhan_cac_con.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/window_statistics")
    parser.add_argument("--variant", choices=["no_ica", "ica"], default="no_ica")
    parser.add_argument("--fold", choices=["fold_1", "fold_2", "fold_3"])
    parser.add_argument("--review", type=Path, default=ROOT / "data/ica_component_review.csv")
    parser.add_argument("--review-confirmed", action="store_true",
                        help="Confirm manual ICA review for the selected folds.")
    parser.add_argument("--index-only", action="store_true", help="Count windows without reading EEG samples.")
    parser.add_argument("--check-batch", action="store_true", help="Read one train batch after preparing stats.")
    args = parser.parse_args()
    if args.variant == "ica" and not args.index_only and not args.review_confirmed:
        parser.error("ICA requires --review-confirmed after manual review")
    if args.index_only and args.check_batch:
        parser.error("--check-batch requires statistics")
    config, splits = load_project(ROOT)
    window_settings(config)
    records = project_records(args.processed, args.inventory, args.annotations)
    for fold in splits["fold_design"]["folds"]:
        if args.fold and fold["fold_id"] != args.fold:
            continue
        groups = split_records(records, fold)
        counts = {role: summarize(subset) for role, subset in groups.items()}
        print(f'{fold["fold_id"]} window counts: {json.dumps(counts)}')
        if args.index_only:
            continue
        ica, signature = (fold_ica(args.processed, args.review, fold)
                          if args.variant == "ica" else (None, ""))
        stats = prepare_stats(records, fold, config["data"]["channel_order"], args.variant,
                              ica=ica, signature=signature)
        stats["window_counts"] = counts
        stats["seed"] = config["seed"]
        stats["configuration"] = config
        stats["environment"] = environment_metadata()
        stats["dataset_source"] = splits["dataset"]
        args.output.mkdir(parents=True, exist_ok=True)
        destination = args.output / f'{fold["fold_id"]}_{args.variant}.json'
        destination.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        if args.check_batch:
            loaders = make_loaders(records, fold, config, stats, variant=args.variant,
                                   ica=ica, signature=signature)
            x, y = next(iter(loaders["train"]))
            print(f"Train batch shapes: {tuple(x.shape)}, {tuple(y.shape)}")
        print(f'{fold["fold_id"]}: saved train-only normalization')


if __name__ == "__main__":
    main()
