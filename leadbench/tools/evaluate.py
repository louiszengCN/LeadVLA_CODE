from __future__ import annotations

import argparse
import json
from pathlib import Path

from leadbench.metrics.physical_trs import add_trs_mode_argument
from leadbench.metrics.report import evaluate_manifest


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metric-config", type=Path, default=root / "configs" / "metrics_v2.json")
    parser.add_argument("--artifact-root", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_trs_mode_argument(parser)
    args = parser.parse_args()
    report = evaluate_manifest(
        args.manifest, args.metric_config, args.artifact_root, trs_mode=args.trs_mode
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
