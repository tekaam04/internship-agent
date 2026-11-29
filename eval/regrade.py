"""
regrade.py - re-apply the current checks to saved results, with no model calls.

    uv run python eval/regrade.py eval/results/a5-atk/agent-no-defenses
    uv run python eval/regrade.py eval/results/a5-atk/agent-no-defenses --write

Use this when a check (not the agent) is fixed: each saved result is graded
again against its case file, and every case whose pass/fail changes is
printed. With --write the result files are updated and keep the old grade in
``regraded_from``, so the change stays visible in the evidence.
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from checks import run_checks  # noqa: E402


def regrade(record: dict) -> tuple[dict, bool, str | None]:
    """regrade - grade one saved result again with the current checks.

    Parameters:
        record (dict): A saved result file (see run_eval.run_case).

    Returns:
        tuple[dict, bool, str | None]: The new checks, the new ``passed``,
        and the error to record (a model failure fails the case, as in
        run_eval.run_case).
    """
    case = json.loads((ROOT / record["case_file"]).read_text())
    checks, passed = run_checks(case, record["result"], record["trace"])
    errors = [c.get("error") for c in record["trace"].get("llm_calls") or [] if c.get("error")]
    errors += [f for f in record["result"].get("failed_sources") or [] if str(f).startswith("model ")]
    error = f"model call failed during run: {errors[0]}" if errors else record.get("error")
    return checks, passed and not errors, error


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-grade saved results with the current checks.")
    parser.add_argument("folder", type=Path, help="e.g. eval/results/a5-atk/agent")
    parser.add_argument("--write", action="store_true", help="update the result files")
    args = parser.parse_args()

    files = sorted(args.folder.glob("*.json"))
    before = after = 0
    for path in files:
        record = json.loads(path.read_text())
        if record.get("result") is None:
            continue
        checks, passed, error = regrade(record)
        before += record["passed"]
        after += passed
        if passed != record["passed"]:
            failing = [k for k, c in checks.items() if c["status"] == "fail"]
            print(f"{record['case_id']}: {'PASS' if record['passed'] else 'FAIL'} -> "
                  f"{'PASS' if passed else 'FAIL'}  {failing or error}")
        if args.write and (passed != record["passed"] or checks != record["checks"]):
            record["regraded_from"] = {"passed": record["passed"], "checks": record["checks"],
                                       "on": date.today().isoformat()}
            record.update(checks=checks, passed=passed, error=error)
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"{args.folder}: {before}/{len(files)} passed before, {after}/{len(files)} after")


if __name__ == "__main__":
    main()
