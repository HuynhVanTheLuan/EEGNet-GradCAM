"""Parse CHB-MIT summary files into sample-indexed labels and seizure plots."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.chbmit_summary import write_chbmit_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse CHB-MIT summary files, apply file exclusion rules, and plot seizure checks."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/chbmit"),
        help="Path to the local CHB-MIT root containing chbXX/chbXX-summary.txt.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
        help="Path to base configuration YAML.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kiem_tra_nhan_con"),
        help="Output directory for the recording inventory, seizure labels, verification list, and plots.",
    )
    parser.add_argument(
        "--min-plots",
        type=int,
        default=12,
        help="Minimum number of seizures selected for signal-alignment verification plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = write_chbmit_outputs(
        data_root=args.data_root,
        output_dir=args.output_dir,
        config_path=args.config,
        min_verification_plots=args.min_plots,
    )
    print(
        f"Parsed {summary['recordings_total']} recordings "
        f"(excluded={summary['recordings_excluded']}) and {summary['seizures_total']} seizures."
    )
    print(
        f"Verification selection={summary['verification_selected']}: "
        f"plotted={summary['verification_plotted']}, "
        f"missing_edf={summary['verification_missing_edf']} -> {summary['output_dir']}"
    )


if __name__ == "__main__":
    main()
