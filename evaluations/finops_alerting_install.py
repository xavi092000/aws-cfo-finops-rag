"""Integrate frozen-path alert rules without replacing unrelated configuration."""
from __future__ import annotations

import argparse
from pathlib import Path

PROM = "deploy/observability/prometheus.yml"
COMPOSE = "docker-compose.yml"
RULES = "deploy/observability/alerts.yml"
TESTS = "deploy/observability/alerts.test.yml"


def insert(raw: bytes, anchor: bytes, extra: bytes, *, before: bool) -> bytes:
    nl = b"\r\n" if b"\r\n" in raw else b"\n"
    if nl == b"\r\n" and b"\n" in raw.replace(nl, b""):
        raise ValueError("Mixed line endings; inspect configuration manually")
    anchor = anchor.replace(b"\n", nl)
    extra = extra.replace(b"\n", nl)
    target = extra + anchor if before else anchor + extra
    if raw.count(anchor) != 1:
        raise ValueError("Expected exactly one configuration anchor")
    if raw.count(target) == 1:
        if raw.count(b"/etc/prometheus/alerts.yml") != 1:
            raise ValueError("Duplicate or conflicting alert configuration")
        return raw
    if b"/etc/prometheus/alerts.yml" in raw:
        raise ValueError("Conflicting alerts.yml configuration")
    return raw.replace(anchor, target, 1)


def plan(root: Path) -> dict[Path, bytes]:
    for name in (RULES, TESTS):
        if not (root / name).is_file():
            raise ValueError("Missing " + name)
    p, c = root / PROM, root / COMPOSE
    prom = p.read_bytes()
    if b"rule_files:" in prom and b"/etc/prometheus/alerts.yml" not in prom:
        raise ValueError("Existing rule_files; inspect manually")
    return {
        p: insert(prom, b"scrape_configs:\n",
                  b"rule_files:\n  - /etc/prometheus/alerts.yml\n\n", before=True),
        c: insert(c.read_bytes(),
                  b"      - ./deploy/observability/prometheus.yml:/etc/prometheus/prometheus.yml:ro\n",
                  b"      - ./deploy/observability/alerts.yml:/etc/prometheus/alerts.yml:ro\n",
                  before=False),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        changes = plan(root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ALERTING_INSTALL_STOP: {exc}\n")
    pending = [path for path, data in changes.items() if path.read_bytes() != data]
    if args.apply:
        for path in pending:
            path.write_bytes(changes[path])
        print("FINOPS_ALERTING_INTEGRATED")
    else:
        print("FINOPS_ALERTING_CHECK_OK", "pending=" + str(len(pending)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
