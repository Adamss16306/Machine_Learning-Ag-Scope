"""Audit tuning results. Final export requires an explicit team review file."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from .analysis import FINAL, combine, reviewed_rows
from .registry import read_rows, write_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("members", type=Path, nargs="+", help="Folders with summary.csv and folds.csv")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--reviewed-ids", type=Path, help="Reviewed CSV containing candidate_id")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        rows = combine(args.members)
        final = None
        if args.reviewed_ids is not None:
            decisions = read_rows(args.reviewed_ids, ("candidate_id",))
            final = reviewed_rows(rows, [r["candidate_id"] for r in decisions])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            stage = Path(temp) / "tables"
            write_rows(stage / "combined_tuning.csv", rows, list(rows[0]))
            if final is not None:
                write_rows(stage / "selected_configurations.csv", final, FINAL)
            stage.rename(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(rows)} candidates. Reports saved to {args.output}")


if __name__ == "__main__":
    main()
