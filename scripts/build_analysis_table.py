"""构建 T6 预注册（`prereg-v1`）主分析数据表一键脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.analysis_table import build_preregistered_analysis_tables  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="按 docs/PREREGISTRATION.md 构建 T6 主分析数据表")
    parser.add_argument("--interim-dir", type=Path, default=ROOT / "data/interim")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument(
        "--summary-json", type=Path, default=ROOT / "outputs/t6/t6_data_build_summary.json"
    )
    parser.add_argument(
        "--manifest-json",
        type=Path,
        default=ROOT / "outputs/manifest/t6_analysis_table_checksums.json",
    )
    args = parser.parse_args()

    summary = build_preregistered_analysis_tables(
        interim_dir=args.interim_dir,
        out_dir=args.out_dir,
        summary_json_path=args.summary_json,
        manifest_json_path=args.manifest_json,
    )
    print(
        json.dumps(
            {
                "counts": summary["counts"],
                "slice_summary": summary["slice_summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
