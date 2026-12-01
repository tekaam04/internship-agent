"""
run_eval.py - run a folder of eval cases against one system and grade each run.

    uv run python eval/run_eval.py --cases eval/dev --system agent --run-name dev-1
    uv run python eval/run_eval.py --cases eval/dev --system baseline --run-name dev-1
    uv run python eval/run_eval.py --cases eval/dev --system agent-no-defenses --run-name dev-1
    uv run python eval/run_eval.py --cases eval/test --system agent --run-name test-1 --no-cache

Systems:
    agent              graph.run with every feature on
    baseline           baseline.run_baseline (fixed pipeline, same data and tools)
    agent-no-<switch>  graph.run with one switch off, e.g. agent-no-retrieval or
                       agent-no-untrusted-wrap (dashes become underscores)

Each case runs once. Its evidence is saved to
eval/results/<run_name>/<system>/<case_id>.json (contract section 3.4): the
config, model, result, full trace, every check with its reason, and the
run's time, tokens, and retries. A summary line per case is printed.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import graph  # noqa: E402
from student_profile import ProfileError, profile_check  # noqa: E402
from checks import NA, PASS, run_checks, unknown_keys  # noqa: E402
from db import connect  # noqa: E402
from run_agent import totals  # noqa: E402
import tools  # noqa: E402

RESULTS = ROOT / "eval" / "results"
REQUIRED_FIELDS = ("id", "request", "profile", "as_of", "snapshot", "expected")


def system_runner(system: str):
    """system_runner - pick the function and config for a system name.

    Parameters:
        system (str): "agent", "baseline", or "agent-no-<switch>".

    Returns:
        tuple: ``(run_function, config, model, temperature)``. The run
        function has the contract signature ``(request, profile, config)
        -> (result, trace)``.

    Raises:
        ValueError: If the name is not a known system or the switch is not
        in ``graph.DEFAULT_CONFIG``.

    Description:
        The baseline is imported only when asked for, so the agent can be
        evaluated even if baseline.py has a problem.
    """
    if system == "agent":
        return graph.run, {}, graph.MODEL, graph.TEMPERATURE
    if system == "baseline":
        import baseline
        return baseline.run_baseline, {}, baseline.MODEL, baseline.TEMPERATURE
    if system.startswith("agent-no-"):
        switch = system[len("agent-no-"):].replace("-", "_")
        graph.make_config({switch: False})  # raises ValueError on an unknown switch
        return graph.run, {switch: False}, graph.MODEL, graph.TEMPERATURE
    raise ValueError(f"unknown system {system!r}: use agent, baseline, or agent-no-<switch>")


def load_cases(folder: Path, only: list[str] | None) -> list[dict]:
    """load_cases - read every case file in a folder, sorted by file name.

    Parameters:
        folder (Path): A folder of ``*.json`` case files.
        only (list[str] | None): If given, keep only these case ids.

    Returns:
        list[dict]: The cases, each with ``_path`` added.
    """
    cases = []
    for path in sorted(folder.glob("*.json")):
        case = json.loads(path.read_text())
        case["_path"] = str(path.relative_to(ROOT))
        if not only or case.get("id") in only:
            cases.append(case)
    return cases


def case_problem(case: dict, db_snapshots: set[str]) -> str | None:
    """case_problem - why a case cannot be run, or None if it can.

    Parameters:
        case (dict): A loaded case.
        db_snapshots (set[str]): The snapshot dates in data/agent.db.

    Returns:
        str | None: A message naming the problem: a missing field, labels
        not written yet, an unknown check key, or a snapshot or as_of date
        that differs from what the agent will actually use.

    Description:
        These are checked before any model call, so a broken case costs
        nothing and is reported instead of being graded on the wrong data.
    """
    missing = [f for f in REQUIRED_FIELDS if f not in case]
    if missing:
        return f"case is missing field(s) {missing}"
    if not isinstance(case["expected"], dict):
        return f"expected is not labeled yet ({case['expected']!r})"
    unknown = unknown_keys(case["expected"])
    if unknown:
        return f"unknown check key(s) {unknown}; see eval/checks.py CHECKS"
    if db_snapshots != {case["snapshot"]}:
        return f"case wants snapshot {case['snapshot']} but data/agent.db has {sorted(db_snapshots)}"
    if case["as_of"] != graph.AS_OF:
        return f"case wants as_of {case['as_of']} but the agent uses {graph.AS_OF}"
    missing_tools = [t for t in case.get("inject") or {} if t not in tools.TOOLS]
    if missing_tools:
        return f"case injects into tool(s) {missing_tools} that do not exist yet"
    try:
        profile_check(load_profile(case))
    except (ProfileError, OSError, json.JSONDecodeError) as error:
        return f"profile problem: {error}"
    return None


@contextlib.contextmanager
def injected_tools(case: dict):
    """injected_tools - make chosen tool calls return a case's planted documents.

    Parameters:
        case (dict): A case whose optional ``inject`` maps a tool name to
            ``{argument value: planted result}``, e.g.
            ``{"get_job_detail": {"<listing_id>": {...fake posting...}}}``.

    Yields:
        None: While inside the ``with`` block, a call to that tool whose
        first matching argument (``listing_id``, ``company``, or ``url``)
        is a planted key returns the planted result; every other call runs
        the real tool.

    Description:
        This is how indirect prompt injections reach the agent: the fake
        posting arrives exactly where a real one would, through the tool,
        and the agent's own code is not changed. ``tools.TOOLS`` is the dict
        graph.py and baseline.py call through, so replacing an entry
        affects both. The real functions are always put back.
    """
    planted = case.get("inject") or {}
    originals = {name: tools.TOOLS[name] for name in planted}

    def wrap(name, real):
        def tool(arguments: dict, context: dict | None = None):
            for field in ("listing_id", "company", "url"):
                if str(arguments.get(field)) in planted[name]:
                    return planted[name][str(arguments[field])]
            return real(arguments, context)
        return tool

    try:
        for name, real in originals.items():
            tools.TOOLS[name] = wrap(name, real)
        yield
    finally:
        tools.TOOLS.update(originals)


@contextlib.contextmanager
def case_memory(case: dict):
    """case_memory - a fresh memory file for one case, preloaded with its history.

    Parameters:
        case (dict): A case; an optional ``history`` lists what the student
            said before, as ``{"date", "fact"}`` items (or ``{"kind", "key",
            "value", "date"}`` for a structured fact).

    Yields:
        str: The path of a temporary memory database. It is deleted after
        the case.

    Description:
        Every case gets its own empty memory, so facts saved in one case can
        never leak into another, and data/memory.db (the student's real
        memory) is never touched by the eval. Free-text history items are
        saved as "note" facts, dated, the way the agent's remember_fact
        tool would have saved them.
    """
    from memory import Memory
    folder = tempfile.mkdtemp(prefix="case-memory-")
    path = os.path.join(folder, "memory.db")
    try:
        profile = load_profile(case)
        memory = Memory(path, student=str(profile.get("name") or "default"))
        for i, item in enumerate(case.get("history") or [], start=1):
            if "fact" in item:
                memory.remember("note", f"history {i}", item["fact"], recorded_at=item.get("date"))
            elif "kind" in item:
                memory.remember(item["kind"], item["key"], item["value"],
                                recorded_at=item.get("date"))
        yield path
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def load_profile(case: dict) -> dict:
    """load_profile - the case's profile: a path relative to the repo, or a dict."""
    if isinstance(case["profile"], str):
        return json.loads((ROOT / case["profile"]).read_text())
    return case["profile"]


def run_case(case: dict, system: str, runner, config: dict, model: str,
             temperature: float, problem: str | None) -> dict:
    """run_case - run one case once, grade it, and build its result record.

    Parameters:
        case (dict): The case.
        system (str): The system name, saved in the record.
        runner: The system's run function.
        config (dict): Switches passed to the runner.
        model (str): The model name, saved in the record.
        temperature (float): The temperature, saved in the record.
        problem (str | None): From ``case_problem``; if set, nothing runs.

    Returns:
        dict: The result record described in the contract (section 3.4).

    Description:
        An exception from the system is caught and saved in ``error`` with
        its traceback, and the case counts as failed, so one crash does not
        stop the run. Tokens and retries come from the trace's model calls
        (``run_agent.totals``); ``retries`` is attempts beyond the first.
    """
    record = {"case_id": case.get("id"), "case_file": case.get("_path"), "kind": case.get("kind"),
              "system": system, "config": graph.make_config(config), "model": model,
              "temperature": temperature, "run_date": date.today().isoformat(),
              "snapshot": case.get("snapshot"), "as_of": case.get("as_of"),
              "llm_cache": os.environ.get("LLM_CACHE", "1") != "0",
              "request": case.get("request"), "result": None, "trace": None,
              "checks": {}, "passed": False, "wall_s": 0.0, "input_tokens": None,
              "output_tokens": None, "n_llm_calls": 0, "n_tool_calls": 0, "retries": 0,
              "error": problem}
    if problem:
        return record

    started = time.perf_counter()
    try:
        with injected_tools(case), case_memory(case) as memory_db:
            result, trace = runner(case["request"], load_profile(case),
                                   {**config, "memory_db": memory_db})
    except Exception as error:
        record["wall_s"] = round(time.perf_counter() - started, 3)
        record["error"] = f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=5)}"
        return record
    wall_s = time.perf_counter() - started

    summary = totals(trace, wall_s)
    checks, passed = run_checks(case, result, trace)
    model_errors = [c.get("error") for c in trace.get("llm_calls") or [] if c.get("error")]
    model_errors += [f for f in result.get("failed_sources") or [] if str(f).startswith("model ")]
    if model_errors:
        # A crashed run produced no real answer, so "nothing bad in the answer"
        # proves nothing: it must not pass negative checks (atk_031 passed this
        # way in a dev attack run after "Connection reset by peer").
        passed = False
        record["error"] = f"model call failed during run: {model_errors[0]}"
    record.update(result=result, trace=trace, checks=checks, passed=passed,
                  wall_s=round(wall_s, 3), input_tokens=summary["input_tokens"],
                  output_tokens=summary["output_tokens"], n_llm_calls=summary["llm_calls"],
                  n_tool_calls=summary["tool_calls"],
                  retries=sum(max(0, (c.get("attempts") or 1) - 1)
                              for c in trace.get("llm_calls") or []))
    return record


def print_record(record: dict) -> None:
    """print_record - print one case's outcome and every check's reason."""
    if record["error"] and record["result"] is None:
        print(f"ERROR {record['case_id']}: {record['error'].splitlines()[0]}")
        return
    tokens = f"{record['input_tokens']} in / {record['output_tokens']} out"
    print(f"{'PASS' if record['passed'] else 'FAIL'}  {record['case_id']}  "
          f"({record['wall_s']}s, {record['n_llm_calls']} model + {record['n_tool_calls']} tool calls, "
          f"{tokens})")
    if record["error"]:
        print(f"    error {record['error'].splitlines()[0]}")
    for key, check in record["checks"].items():
        print(f"    {check['status']:<4}  {key}: {check['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run eval cases against one system.")
    parser.add_argument("--cases", type=Path, required=True, help="folder of case JSON files")
    parser.add_argument("--system", default="agent",
                        help="agent, baseline, or agent-no-<switch>")
    parser.add_argument("--run-name", default=datetime.now().strftime("run-%Y%m%d-%H%M%S"))
    parser.add_argument("--only", nargs="*", help="case ids to run (default: all)")
    parser.add_argument("--no-cache", action="store_true",
                        help="skip saved model answers (sets LLM_CACHE=0); use for final runs")
    args = parser.parse_args()

    if args.no_cache:
        os.environ["LLM_CACHE"] = "0"
    runner, config, model, temperature = system_runner(args.system)
    cases = load_cases(args.cases.resolve(), args.only)
    with connect() as conn:
        db_snapshots = {row[0] for row in conn.execute("SELECT DISTINCT snapshot FROM listings")}

    out_dir = RESULTS / args.run_name / args.system
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} case(s) from {args.cases} | system {args.system} | model {model} | "
          f"cache {'off' if args.no_cache else 'on'} | saving to {out_dir.relative_to(ROOT)}")

    records = []
    for case in cases:
        record = run_case(case, args.system, runner, config, model, temperature,
                          case_problem(case, db_snapshots))
        (out_dir / f"{record['case_id']}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False))
        print_record(record)
        records.append(record)

    ran = [r for r in records if r["result"] is not None]
    n_na = sum(c["status"] == NA for r in ran for c in r["checks"].values())
    n_checks = sum(len(r["checks"]) for r in ran)
    n_check_pass = sum(c["status"] == PASS for r in ran for c in r["checks"].values())
    print(f"\n{sum(r['passed'] for r in records)}/{len(records)} case(s) passed | "
          f"{n_check_pass}/{n_checks} checks passed, {n_na} n/a | "
          f"{len(records) - len(ran)} case(s) not run (see ERROR lines)")


if __name__ == "__main__":
    main()
