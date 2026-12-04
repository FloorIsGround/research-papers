#!/usr/bin/env python3
"""Main reproducible experiment & verification entrypoint for carry-monoid-recovery."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from carry_monoid.experiments import run_experiment_suite  # noqa: E402
from carry_monoid.historical_audit import audit_historical_snapshot  # noqa: E402
from carry_monoid.verifier import verify_certificate_file  # noqa: E402


def verify_saved_certificates(cert_dir: Path) -> int:
    certs = sorted(cert_dir.glob("*_certificate.json"))
    if not certs:
        print(f"No certificate files found in {cert_dir}", file=sys.stderr)
        return 1
    all_ok = True
    for p in certs:
        res = verify_certificate_file(p, require_margins=True)
        print(
            f"  [VERIFIER] {p.name}: passed={res.passed} status={res.primary_status} "
            f"phi={res.to_dict()['phi']} reach={res.reachable_states} raw_assoc={res.raw_assoc_hits}/{res.raw_assoc_total}"
        )
        if not res.passed:
            all_ok = False
    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run carry-monoid recovery experiments and verification.")
    parser.add_argument(
        "--mode",
        choices=("full", "quick", "verify-only"),
        default="full",
        help="full: N=30 seeds/arm (1600 steps); quick: N=3 seeds/arm (1600 steps); verify-only: audit & verify saved artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "results",
        help="Directory for experiment JSON artifacts.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes (default: 4; use 1 for serial execution).",
    )
    args = parser.parse_args()

    snapshot_path = ROOT / "data" / "provenance" / "track3_historical_snapshot.json"
    hist_audit = audit_historical_snapshot(snapshot_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "historical_audit.json").write_text(json.dumps(hist_audit, indent=2), encoding="utf-8")
    print(f"Saved historical audit to {args.output_dir / 'historical_audit.json'}")

    if args.mode == "verify-only":
        return verify_saved_certificates(args.output_dir / "certified_examples")

    n_seeds = 30 if args.mode == "full" else 3
    run_experiment_suite(
        output_dir=args.output_dir,
        n_seeds=n_seeds,
        steps=1600,
        base_seed=42000,
        include_w1024=True,
        workers=args.workers,
    )
    print("\n=== Independently Re-verifying Saved Certificate Artifacts ===")
    return verify_saved_certificates(args.output_dir / "certified_examples")


if __name__ == "__main__":
    raise SystemExit(main())
