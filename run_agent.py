"""
run_agent.py - run the agent on one request and save the result and trace.

    uv run python run_agent.py "new software or ML internships posted since Monday that fit me"
    uv run python run_agent.py "quant internships in NYC" --profile profiles/other.json

The default profile is profiles/me.json, your own (copy profiles/template.json).

Writes runs/<timestamp>.json (result plus full trace) and runs/<timestamp>.md
(a readable report), and prints the ranked list with run totals and what the
run cost (see usage.py).
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import usage
from deadlines import label, parse_deadline
from graph import AS_OF, MAX_STEPS, MODEL, run
from student_profile import ProfileError, load_profile

RUNS = Path(__file__).parent / "runs"
# Your own profile.
DEFAULT_PROFILE = Path(__file__).parent / "profiles" / "me.json"


def totals(trace: dict, wall_s: float) -> dict:
    """totals - sum a run's model usage, tool calls, and time.

    Parameters:
        trace (dict): The trace returned by ``graph.run``.
        wall_s (float): Wall-clock seconds for the whole run.

    Returns:
        dict: Counts of model calls (and how many failed), tool calls, input
        and output tokens (None if any successful call did not report them),
        seconds spent in model calls, in tool calls, and waiting on throttles
        or backoff, and wall time.

    Description:
        A failed model call has only an ``error``, so it is counted in
        ``failed_llm_calls`` and left out of the token and time sums.
    """
    llm = [c for c in trace["llm_calls"] if "error" not in c]
    tokens_known = all(c["input_tokens"] is not None for c in llm)
    return {
        "llm_calls": len(llm),
        "failed_llm_calls": len(trace["llm_calls"]) - len(llm),
        "tool_calls": len(trace["tool_calls"]),
        "cached_llm_calls": sum(c["cached"] for c in llm),
        "input_tokens": sum(c["input_tokens"] for c in llm) if tokens_known else None,
        "output_tokens": sum(c["output_tokens"] or 0 for c in llm) if tokens_known else None,
        "llm_s": round(sum(c["latency_s"] for c in llm), 2),
        "tool_s": round(sum(t["latency_s"] for t in trace["tool_calls"]), 2),
        "wait_s": round(sum(c["wait_s"] for c in llm), 2),
        "wall_s": round(wall_s, 2),
    }


def format_report(request: str, result: dict, trace: dict, summary: dict) -> str:
    """format_report - render one run as markdown.

    Parameters:
        request (str): The request text.
        result (dict): The result returned by ``graph.run``.
        trace (dict): The trace returned by ``graph.run``.
        summary (dict): The run totals from ``totals``.

    Returns:
        str: A markdown report with the ranked roles, notes, failed sources,
        totals, and the tool sequence.
    """
    lines = [f"# Run: {request}", "",
             f"Model: `{MODEL}` | As of: {AS_OF} | Step limit: {MAX_STEPS}", "",
             "## Ranked roles", ""]
    if not result["roles"]:
        lines.append("No roles returned.")
    for role in result["roles"]:
        deadline = parse_deadline(role["deadline"])
        lines += [f"{role['rank']}. **{role['company']} - {role['title']}** "
                  f"({', '.join(role['locations'])}; posted {role['date_posted']}; "
                  f"deadline: {label(deadline) if deadline else role['deadline']})"
                  + (f" [saved {role['application']['set_on']}]" if role.get("application") else ""),
                  f"   - Apply: {role['url']}"
                  + (f" (also: {', '.join(role['other_urls'])})" if role.get("other_urls") else ""),
                  "   - Checks: " + ", ".join(f"{name.replace('_', ' ')} {c['status']}"
                                             for name, c in (role.get("constraints") or {}).items()),
                  f"   - Fit: {role['fit_reason']}"]
        if role["key_requirements"]:
            lines.append(f"   - Requirements: {'; '.join(role['key_requirements'])}")
    lines += ["", "## Notes", "", result["notes"] or "None."]
    if result.get("outreach_summary"):
        lines += ["", "## Outreach (from the tool records)", "", result["outreach_summary"]]
    for point in result.get("talking_points") or []:
        lines.append(f"- Talking point: {point['text']} (source: {point['source_url']})")
    for draft in result.get("drafts") or []:
        lines += [f"- Draft {draft['draft_id']} to {draft['to_name'] or '(no name)'}, "
                  f"follow up {draft['due_date']}: {draft['subject']}", "", draft["body"], ""]
    for event in result.get("events") or []:
        lines.append(f"- Event ({event['status']}): {event['title']} on {event['date']}")
    for contact in result.get("contacts") or []:
        lines.append(f"- Contact: {contact['name']}, {contact['role']} (source: {contact['source']})")
    if result["failed_sources"]:
        lines += ["", "## Failed sources", ""] + [f"- {f}" for f in result["failed_sources"]]
    if result.get("unsupported_requirements"):
        lines += ["", "## Requirements removed (not found in the posting text)", ""]
        for item in result["unsupported_requirements"]:
            why = "" if item["posting_read"] else " (posting not read)"
            lines.append(f"- {item['company']}{why}: {'; '.join(item['requirements'])}")
    if result["dropped"]:
        lines += ["", "## Dropped (not returned by any tool)", "",
                  ", ".join(result["dropped"])]
    lines += ["", "## Totals", "", "```", json.dumps(summary, indent=2), "```",
              "", "## Tool sequence", ""]
    for record in trace["tool_calls"]:
        outcome = f"error: {record['error']}" if record.get("error") else "ok"
        lines.append(f"{record['step']}. `{record['tool']}({json.dumps(record['arguments'])})` "
                     f"- {outcome} ({record['latency_s']}s)"
                     f"{': ' + record['thought'] if record['thought'] else ''}")
    return "\n".join(lines) + "\n"


class RunError(Exception):
    """RunError - a run could not start; the message says why and what to do."""


class NoProfileError(RunError):
    """The profile file does not exist."""


class BadProfileError(RunError):
    """The profile file exists but is malformed (see student_profile.py)."""


class OverBudgetError(RunError):
    """This month's spend has reached USAGE_MONTHLY_BUDGET."""


class NoListingsError(RunError):
    """No SimplifyJobs list is loaded and none could be downloaded."""


def _execute(request: str, profile_path: Path, refresh: bool, session: str | None,
             confirm: bool, log) -> tuple[dict, Path, dict]:
    """_execute - the shared body of ``run_request`` and ``main``.

    Returns:
        tuple[dict, Path, dict]: The saved record, the file stem it was saved
        under (``runs/<timestamp>``), and this run's billed usage from
        ``usage.totals``.
    """
    profile_path = Path(profile_path)
    if not profile_path.exists():
        hint = (" Make yours: cp profiles/template.json profiles/me.json, then fill it in."
                if profile_path == DEFAULT_PROFILE else "")
        raise NoProfileError(f"Profile not found: {profile_path}.{hint}")
    spent, budget = usage.budget_status()
    if budget is not None and spent >= budget:
        raise OverBudgetError(f"Monthly budget reached: ${spent:.4f} of ${budget:.2f} spent this month. "
                              "Raise USAGE_MONTHLY_BUDGET in .env to keep going.")
    try:
        profile, warnings = load_profile(profile_path)
    except ProfileError as error:
        raise BadProfileError(f"Profile error: {error}") from error
    for warning in warnings:
        log(f"Profile warning: {warning}")
    import refresh as refresh_module
    loaded = refresh_module.ensure_fresh() if refresh else refresh_module.loaded_snapshot()
    if loaded is None:
        raise NoListingsError("No listings loaded. Run: uv run python refresh.py")
    if loaded != AS_OF:
        log(f"Note: the listings are from {loaded}, but today is {AS_OF}. "
            "Roles posted since then are missing.")
    started = time.perf_counter()
    started_at = datetime.now().isoformat(timespec="seconds")
    config = {"student_confirmed": confirm, "session_id": session}
    result, trace = run(request, profile, config)
    if session:
        from graph import make_config, student_memory
        memory = student_memory(profile, make_config(config))
        if memory is not None:
            memory.add_turn(session, "user", request)
            memory.add_turn(session, "assistant", result["notes"] or
                            f"Returned {len(result['roles'])} role(s).")
    summary = totals(trace, time.perf_counter() - started)
    run_usage = usage.totals(since=started_at)
    summary["cost_usd"] = round(run_usage["cost_usd"], 6)

    RUNS.mkdir(exist_ok=True)
    stem = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
    record = {"request": request, "profile": str(profile_path), "model": MODEL,
              "as_of": AS_OF, "listings_from": loaded, "result": result, "trace": trace, "totals": summary}
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    stem.with_suffix(".md").write_text(format_report(request, result, trace, summary))
    return record, stem, run_usage


def run_request(request: str, profile_path: Path = DEFAULT_PROFILE, refresh: bool = True, *,
                session: str | None = None, confirm: bool = False, log=print) -> dict:
    """run_request - run the agent on one request and save runs/<timestamp>.json and .md.

    Parameters:
        request (str): What to look for.
        profile_path (Path): The profile file, default profiles/me.json.
        refresh (bool): Download today's list first if the loaded one is older.
        session (str | None): Conversation id (earlier turns are remembered).
        confirm (bool): Allow the agent to write calendar events.
        log (callable): Where profile warnings and the stale-list note go.

    Returns:
        dict: The record as saved in runs/<id>.json, plus ``id`` (the file
        stem, e.g. "20261219-234904"), which is not part of the saved file.

    Raises:
        NoProfileError, BadProfileError, OverBudgetError, NoListingsError:
        All subclasses of ``RunError``, raised before any model call.
    """
    record, stem, _ = _execute(request, profile_path, refresh, session, confirm, log)
    return {**record, "id": stem.name}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the internship agent on one request.")
    parser.add_argument("request")
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--session", help="conversation id: earlier turns are remembered "
                        "(summarized once they get long)")
    parser.add_argument("--confirm", action="store_true",
                        help="I confirm: the agent may write calendar events in this run")
    parser.add_argument("--no-refresh", action="store_true",
                        help="use the listings already loaded, even if they are old")
    args = parser.parse_args()

    try:
        record, stem, run_usage = _execute(args.request, args.profile, not args.no_refresh,
                                           args.session, args.confirm, print)
    except RunError as error:
        raise SystemExit(str(error))
    print(stem.with_suffix(".md").read_text())
    print(f"Saved {stem.with_suffix('.md').name} and {stem.with_suffix('.json').name} in runs/")
    spent, budget = usage.budget_status()
    line = (f"Cost: ${run_usage['cost_usd']:.4f} this run ({run_usage['calls']} billed calls), "
            f"${spent:.4f} this month")
    if budget is not None:
        line += f" of ${budget:.2f} budget ({spent / budget:.0%})"
    print(line + ". Details: uv run python usage.py")
    if budget is not None and spent >= 0.8 * budget:
        print(f"Warning: {spent / budget:.0%} of this month's budget is used.")


if __name__ == "__main__":
    main()
