"""Explicit opt-in CLI for the legacy integration baseline."""
import argparse
from dataclasses import asdict
import json

from .baseline import WeeklyRequest, run_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow external calls and possible charges")
    parser.add_argument("--weeks", type=int, nargs="+", required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    if not args.live:
        parser.error("External calls are disabled. Use --live only with configured credentials and budget.")
    try:
        request = WeeklyRequest(args.question, tuple(args.weeks))
    except ValueError as exc:
        parser.error(str(exc))
    result = run_baseline(request)
    print(json.dumps(asdict(result), ensure_ascii=False))
    return 1 if result.status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
