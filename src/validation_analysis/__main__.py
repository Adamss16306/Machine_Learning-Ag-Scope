"""Export the complete paired validation analysis as CSV tables."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .adapter import CANDLES, RESULTS, runner_reports


def export_reports(tables, destination):
    """Publish a new directory only after every table is written successfully."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}. Choose a new --output.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "tables"
        staging.mkdir()
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False)
        staging.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS,
                        help="Validation directory containing rolling/ and expanding/")
    parser.add_argument("--candles", type=Path, default=CANDLES,
                        help="Independent XAGUSD H4 source CSV (opening timestamps in ms)")
    parser.add_argument("--output", type=Path, help="New folder (default: ROOT/analysis)")
    parser.add_argument("--top-k", type=int, default=2, help="Candidate ranks per model and horizon")
    args = parser.parse_args(argv)
    destination = args.output or args.root / "analysis"
    try:
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}. Choose a new --output.")
        tables = runner_reports(args.root, args.candles, top_k=args.top_k)
        export_reports(tables, destination)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified both windows. Wrote {len(tables)} tables to {destination}")


if __name__ == "__main__":
    main()
