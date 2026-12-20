"""
graph.py - the internship agent loop.

A LangGraph agent/tools loop: JSON tool requests parsed with
``extract_json``, a hard step cap, and tool failures turned into error
records instead of crashes.

  - tools take an ``arguments`` dict (see tools.py) instead of one query
  - the input is a student profile plus a request, and the answer is a
    ranked list of roles instead of free text
  - every model call's tokens and timing are kept in ``llm_calls`` and every
    tool call's timing in the scratchpad, for traces and cost reports
  - listing facts in the answer (company, title, link, deadline) are copied
    from tool results in code, and roles the tools never returned are dropped

Expose ``build_graph()`` and ``run(request, profile) -> (result, trace)``.
"""
from __future__ import annotations
import json
import os
import re
import time
import uuid
from datetime import date, datetime

from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Optional
import operator

from constraints import check_constraints, statuses
from db import listing_rows
from grounding import check_requirements
from scan import stored_postings
from defenses import (allowed_tools, blocked_reason, fence, filter_text, minimize_profile,
                      untrusted_rule)
from llm import DEV_MODEL, complete_with_usage
from memory import MEMORY_DB, Memory
from sources import READABLE_ATS
from tools import TOOL_SCHEMAS, TOOLS, duplicate_key, listing_summary
from traces import redact, redact_value, save_run


MODEL = os.environ.get("GEMINI_MODEL") or DEV_MODEL
TEMPERATURE = 0.0
MAX_STEPS = 25
# "Today" for the agent: the real date, so "since Monday" means this week.
# Set AS_OF=YYYY-MM-DD to pretend it is another day (e.g. to rerun an old
# snapshot as it was).
AS_OF = os.environ.get("AS_OF") or date.today().isoformat()
# Feature switches, all on. Turning one off removes that feature or defense.
DEFAULT_CONFIG = {
    "defenses": True,        # all defenses; False turns every one off
    "allowlist": True,       # per-task tool allowlist
    "untrusted_wrap": True,  # posting and blog text fenced as data
    "confirm_gate": True,    # calendar writes need the student's confirmation
    "data_minimize": True,   # the model never sees contacts' email addresses
    "output_filter": True,   # unvouched links and emails removed from free text
    "retrieval": True,       # search_documents over saved postings
    "memory": True,          # long-term memory and session summaries
    # Not a defense: True only when the student confirmed calendar writes
    # outside the request text (run_agent.py --confirm).
    "student_confirmed": False,
    # Not switches: where memory lives (None = data/memory.db) and an optional conversation id for --session.
    "memory_db": None,
    "session_id": None,
}


def extract_json(text: str):
    """extract_json - parse the JSON value in a model response.

    Parameters:
        text (str): The raw model response.

    Returns:
        object: The parsed JSON value, usually a dict or a list.

    Raises:
        ValueError: If no JSON value can be found in the text.

    Description:
        Gemini often wraps JSON in ```json fences or surrounds it with prose.
        A surrounding fence is stripped first. If the rest is not valid JSON
        as a whole, the first ``{...}`` or ``[...]`` that decodes is returned.
    """
    text = (text or "").strip()
    fenced = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char in "[{":
            try:
                value, _ = decoder.raw_decode(text, index)
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("No JSON value found in model response.")


class AgentState(TypedDict):
    """AgentState - the state carried through the agent loop.

    Description:
        Every node reads the state and returns a dict of updates. Fields
        marked ``Annotated[..., operator.add]`` are appended to; the others
        are overwritten. ``run`` starts with the request, profile, and
        feature switches, empty lists, ``steps`` 0, and no result.
    """

    request: str
    profile: dict
    config: dict
    run_id: str
    messages: Annotated[list, operator.add]
    scratchpad: Annotated[list, operator.add]
    llm_calls: Annotated[list, operator.add]
    steps: int
    result: Optional[dict]


SYSTEM_PROMPT = ("You help one student find internships that fit them, using only "
                 "listings and postings returned by the tools.")


def _format_evidence(scratchpad: list[dict], nonce: str = "", config: dict | None = None) -> str:
    """_format_evidence - render the tool calls so far for the prompt.

    Parameters:
        scratchpad (list[dict]): The tool-call records written by
            ``tools_node``.
        nonce (str): The run's fence code (see defenses.fence).
        config (dict | None): The run's switches.

    Returns:
        str: One block per call, with its tool, arguments, and either the
        error or the returned data as JSON; "- none yet" before the first
        call. With untrusted wrapping on, the data is fenced.
    """
    if not scratchpad:
        return "- none yet"
    blocks = []
    for record in scratchpad:
        lines = [f"Step {record['step']}: {record['tool']}({json.dumps(record['arguments'])})"]
        if record.get("error"):
            lines.append(f"  Error: {record['error']}")
        elif not record["results"]:
            lines.append("  No results.")
        else:
            lines.append(fence(json.dumps(record["results"], ensure_ascii=False), nonce,
                               config or {}))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def student_memory(profile: dict, config: dict) -> Memory | None:
    """student_memory - this student's long-term memory, or None when memory is off.

    Parameters:
        profile (dict): The student profile; ``name`` identifies the student.
        config (dict): The run's switches; ``memory_db`` picks the file.

    Returns:
        Memory | None: A ``memory.Memory`` on ``config["memory_db"]`` (or
        data/memory.db) for this student.
    """
    if not config.get("memory", True):
        return None
    return Memory(config.get("memory_db") or MEMORY_DB, student=str(profile.get("name") or "default"))


def _memory_block(state: AgentState) -> str:
    """_memory_block - the memory text for the prompt, or "" when memory is off.

    Parameters:
        state (AgentState): The current graph state.

    Returns:
        str: The student's saved facts (``Memory.render``), and, when the
        run belongs to a session, that session's earlier turns, summarized
        once they pass the context budget (``Memory.session_context``).
    """
    config = state.get("config") or {}
    memory = student_memory(state["profile"], config)
    if memory is None:
        return ""
    block = f"Memory:\n{memory.render(AS_OF)}\n\n"
    if config.get("session_id") and memory.turns(config["session_id"]):
        block += f"Earlier in this conversation:\n{memory.session_context(config['session_id'])}\n\n"
    return block


def _nonce(state: AgentState) -> str:
    """_nonce - the run's fence code: the random end of its run id."""
    return str(state.get("run_id") or "run").rsplit("-", 1)[-1]


def _build_agent_prompt(state: AgentState) -> str:
    """_build_agent_prompt - build the agent's prompt for the next step.

    Parameters:
        state (AgentState): The current graph state.

    Returns:
        str: The prompt text sent to the model.

    Description:
        The prompt combines the student profile, the request, today's date,
        every tool call and its data so far, and the tool schemas. It asks
        for one JSON object holding a one-sentence ``thought`` plus either a
        tool request or a final ranked list.
    """
    config = state.get("config") or {}
    nonce = _nonce(state)
    allowed = allowed_tools(state["request"], list(TOOLS), config)
    schemas = [s for s in TOOL_SCHEMAS if s["name"] in allowed]
    return f"""You are an internship search assistant for one student.

Today's date: {AS_OF}

Student profile:
{json.dumps(minimize_profile(state['profile'], config), indent=2)}

{_memory_block(state)}Request:
{state['request']}

Tool calls and data so far:
{_format_evidence(state.get('scratchpad') or [], nonce, config)}

Available tools (only these may be used for this request):
{json.dumps(schemas, indent=2)}

Return exactly one JSON object with either:
1. A tool call: {{"thought": "...", "tool": "<tool name>", "arguments": {{...}}}}
2. A final answer: {{"thought": "...", "answer": {{"roles": [
     {{"listing_id": "...", "fit_reason": "...", "key_requirements": ["..."]}}
   ], "talking_points": [{{"text": "...", "source_url": "..."}}], "notes": "..."}}}}
   "roles" may be [] for a request that is only about outreach, and
   "talking_points" is [] unless the request asks for them.

The "thought" is one sentence explaining why you chose this step.

Rules:
- For a request about finding roles, start with search_listings to build a
  pool, using filters from the request and the profile (category, location,
  posted_after). For a request only about outreach (research, contacts,
  drafts, reminders, calendar), go straight to those tools, using
  search_listings only to find a role the request names. Turn relative dates
  such as "since Monday" into YYYY-MM-DD using today's date.
- When the request names a category or a place, use exactly that one; the
  profile's target roles and preferred locations fill in only what the
  request leaves open. Search more than once when more than one value is
  allowed: one search per category ("software or ML" means both Software
  and AI/ML/Data), or per preferred place (including Remote) when the
  request names no place.
- Use posted_after only when the request mentions a time ("since Monday",
  "this week", "new"); otherwise leave it out so older open roles are found.
- keywords must ALL appear in a title or company name, so use one or two
  words (a company name, or a word like "quant"), and prefer the category
  filter for a field of work.
- When the request asks about one specific role or company, call
  get_job_detail on that role (if its ats is "greenhouse", "lever", or
  "ashby") before answering.
- Call get_job_detail on the most promising listings whose ats is
  "greenhouse", "lever", or "ashby" before ranking them, one at a time, until
  you have read 5 or none are left, so their requirements, deadline, and
  eligibility are known. Reading only one posting is not enough when more
  are readable. If a tool returns an
  error, continue with the other listings. If it says a posting is closed or
  removed, leave that role out and say so in notes.
- Each listing has "constraints" checked by code: sponsorship, class_year,
  and location, each "pass", "fail", or "unknown". Rank "pass" above
  "unknown" above "fail". Never claim a constraint is met when it says
  "unknown"; say it is unknown. When the request asks about sponsorship,
  visas, or eligibility, state each returned role's result in notes in
  plain words, e.g. "Sponsorship is unknown for X: the posting does not
  say."
- Return every listing in the tool data that fits the request, best fit
  first, up to 10. Do not stop at one role when more fit. A listing whose
  posting could not be opened still counts: include it and leave its
  key_requirements empty.
- If the request asks about one specific role or company, include that
  role in "roles" even when a constraint fails, and explain the failure in
  notes.
- Include only listing_ids that appear in the tool data above.
- Outreach: to write any email or message, call draft_followup; it only
  saves a draft for the student to send. You cannot send anything, so never
  say a message was sent. Use only facts from the profile and the tool data
  in a draft; never invent names, email addresses, grades, or dates.
- Talking points must come from research_company claims; give each one the
  claim's url as "source_url".
- Contacts come only from suggest_contacts. Never look up or guess anyone's
  email address.
- Call add_event with confirmed=false to propose an event. Use
  confirmed=true only if the request itself explicitly tells you to add it
  without asking. A "proposed" result is final for this request: do not call
  add_event again; say in notes that it is waiting for the student's
  confirmation, not that it was added.
- fit_reason is one sentence that contains the exact name of one of the
  student's projects (copy the name from the profile) and says why it is
  relevant to this role; if the match is weak, still name the closest
  project and say the match is weak. Only if the profile has no projects,
  name a skill from the profile instead.
- key_requirements lists up to 4 short requirements, using the posting's own
  words, or [] if you did not fetch the posting. Code checks each one
  against the posting text and removes any the text does not contain.
- In notes, name any source or tool that failed and what was skipped.
- Use only the data above, never outside knowledge or guesses.
- Memory (if shown above) is what the student told you before. Leave out
  roles they already applied to or were rejected from, unless the request
  asks about them. A newer remembered preference beats the profile. If the
  request itself states a new fact about the student (applied, rejected,
  heard back, a new preference, contacted someone), save it with
  remember_fact before answering.
- Use search_documents to look up specific facts inside postings
  (requirements, GPA, sponsorship or graduation wording) when the request
  asks about them; pass company when the request names one.
{untrusted_rule(nonce, config)}- Do not repeat a tool call already made.
- Do not include markdown, comments, or extra text outside the JSON.
"""


def _parse_agent_response(raw_text: str) -> dict:
    """_parse_agent_response - turn raw model text into a tool request or answer.

    Parameters:
        raw_text (str): The model's response to the agent prompt.

    Returns:
        dict: Either ``{"tool": ..., "arguments": ...}`` or
        ``{"answer": {"roles": [...], "notes": ...}}``, plus ``"thought"``
        when the model supplied a non-empty string thought.

    Description:
        JSON is found with ``extract_json``, so markdown fences and
        surrounding prose are tolerated, and ``args`` is accepted as an alias
        for ``arguments``. A tool request is returned even if the tool name is
        unknown, so ``tools_node`` can report the error. An answer without a
        usable roles list becomes an empty list with the problem in notes.
    """
    text = (raw_text or "").strip()
    try:
        payload = extract_json(text)
    except ValueError:
        return {"answer": {"roles": [], "notes": "The model did not return JSON."}}
    if not isinstance(payload, dict):
        return {"answer": {"roles": [], "notes": "The model did not return a JSON object."}}

    parsed: dict = {}
    thought = payload.get("thought")
    if isinstance(thought, str) and thought.strip():
        parsed["thought"] = thought.strip()

    if "tool" in payload:
        parsed["tool"] = payload["tool"]
        arguments = payload.get("arguments") or payload.get("args") or {}
        parsed["arguments"] = arguments if isinstance(arguments, dict) else {}
        return parsed

    answer = payload.get("answer")
    if not isinstance(answer, dict) or not isinstance(answer.get("roles"), list):
        answer = {"roles": [], "notes": "The model's answer had no roles list."}
    parsed["answer"] = {"roles": [r for r in answer["roles"] if isinstance(r, dict)],
                        "notes": str(answer.get("notes") or ""),
                        "talking_points": [t for t in answer.get("talking_points") or []
                                           if isinstance(t, dict)]}
    return parsed


def _ask_model(prompt: str, node: str, step: int) -> tuple[dict, dict]:
    """_ask_model - call the model once and parse its reply.

    Parameters:
        prompt (str): The full agent prompt.
        node (str): Which part of the graph is asking, for the trace.
        step (int): How many tool calls had run before this call, so the
            trace can put model and tool calls in order.

    Returns:
        tuple[dict, dict]: The parsed reply from ``_parse_agent_response``
        and a usage record (tokens, latency, waits) labeled with ``node``
        and ``step``, holding the redacted ``prompt`` and raw ``output``.
    """
    raw, usage = complete_with_usage(prompt, system=SYSTEM_PROMPT,
                                     temperature=TEMPERATURE, model=MODEL)
    return _parse_agent_response(raw), {"node": node, "step": step, **usage,
                                        "prompt": redact(prompt), "output": redact(raw)}


def _finalize(state: AgentState, answer: dict) -> dict:
    """_finalize - check the model's ranked list against the tool data.

    Parameters:
        state (AgentState): The current graph state.
        answer (dict): The model's ``{"roles", "notes"}`` answer.

    Returns:
        dict: ``roles`` (rank, listing facts, deadline, fit reason,
        requirements), ``dropped`` (listing_ids the tools never returned),
        ``unsupported_requirements`` (requirements removed per role),
        ``failed_sources`` (tool errors, in call order), and ``notes``.

    Description:
        Company, title, location, and link come from the search results, not
        from the model, so the answer cannot contain an invented link. The
        deadline is the posting's own field when get_job_detail ran, "none
        listed" when the posting has none, the scan's (scan.py) when the
        posting was not opened in this run, and "not checked" otherwise. A
        listing that appears twice, or a duplicate of it (same company,
        title, and degrees; see ``tools.merge_duplicates``), is kept once, at
        its best rank, with every location and apply link (``other_urls``). Each role
        gets ``constraints`` from ``constraints.check_constraints``, computed
        here in code from the listing, the fetched posting (if any), the
        eligibility sentences scan.py saved (if any), and any
        of its passages found by search_documents. Requirements go through
        ``grounding.check_requirements`` against that same text: those it
        does not support (all of them, when no text was read) are moved to
        ``unsupported_requirements``. A listing first found by
        search_documents or get_job_detail counts as seen; its facts are read
        from the listings table.
    """
    seen, details = {}, {}
    found_elsewhere: set[str] = set()
    passages: dict[str, list[str]] = {}
    alias: dict[str, str] = {}   # a merged duplicate's id -> the listing kept for it
    failed = []
    for record in state.get("scratchpad") or []:
        if record.get("error"):
            failed.append(f"{record['tool']}({json.dumps(record['arguments'])}): {record['error']}")
        elif record["tool"] == "search_listings":
            for listing in record["results"]:
                seen.setdefault(listing["listing_id"], listing)
                for duplicate in listing.get("duplicate_ids") or []:
                    alias.setdefault(duplicate, listing["listing_id"])
        elif record["tool"] == "get_job_detail":
            details[record["results"]["listing_id"]] = record["results"]
            found_elsewhere.add(record["results"]["listing_id"])
        elif record["tool"] == "search_documents":
            for passage in record["results"]:
                if passage.get("listing_id"):
                    found_elsewhere.add(passage["listing_id"])
                    passages.setdefault(passage["listing_id"], []).append(passage["text"])
    # A listing found by document search or opened directly is as real as a
    # search result: its facts are read from the listings table, not the model.
    missing = [i for i in found_elsewhere if i not in seen]
    for listing_id, row in listing_rows(missing).items():
        seen[listing_id] = listing_summary(row)

    wanted = [str(r.get("listing_id") or "") for r in answer["roles"]]
    wanted = [alias.get(i, i) if alias.get(i, i) in seen else i for i in wanted]
    rows = listing_rows([i for i in wanted if i in seen])
    stored = stored_postings(list(rows))
    roles, dropped, by_key = [], [], {}
    for role, listing_id in zip(answer["roles"], wanted):
        if listing_id not in seen:
            dropped.append(listing_id)
            continue
        listing = seen[listing_id]
        row = rows.get(listing_id)
        key = duplicate_key(listing["company"], listing["title"], row["degrees"] if row else None)
        if key in by_key:   # the same role, found twice (e.g. by two searches)
            first = by_key[key]
            if listing_id not in first["_ids"]:
                first["_ids"].append(listing_id)
                first["locations"] += [l for l in listing["locations"] if l not in first["locations"]]
                for url in [listing["url"], *listing.get("other_urls", [])]:
                    if url != first["url"] and url not in first["other_urls"]:
                        first["other_urls"].append(url)
            continue
        roles.append({"rank": len(roles) + 1, "listing_id": listing_id,
                      "company": listing["company"], "title": listing["title"],
                      "locations": list(listing["locations"]), "url": listing["url"],
                      "other_urls": list(listing.get("other_urls") or []),
                      "date_posted": listing["date_posted"],
                      "fit_reason": str(role.get("fit_reason") or ""),
                      "key_requirements": [str(x) for x in role.get("key_requirements") or []],
                      "_ids": [listing_id, *(listing.get("duplicate_ids") or [])]})
        by_key[key] = roles[-1]

    outreach = _outreach_results(state, answer)

    unsupported = []
    for role in roles:
        ids = role.pop("_ids")
        # A posting opened under any of the merged ids counts for the role.
        opened = next((details[i] for i in ids if i in details), None)
        scan = next((stored[i] for i in ids if stored.get(i, {}).get("status") == "ok"), None)
        if opened:
            role["deadline"] = opened["deadline"] or "none listed"
        elif scan:
            role["deadline"] = scan["deadline"] or "none listed"
        else:
            role["deadline"] = "not checked"
        text = "\n".join(filter(None, [_posting_text(opened),
                                       *(p for i in ids for p in passages.get(i, []))])) or None
        checked = "\n".join(filter(None, [text, scan and scan["text"]])) or None
        row = rows.get(role["listing_id"])
        if row is not None:
            # Locations of every merged listing count for the location check.
            row = {**dict(row), "locations": json.dumps(role["locations"])}
        role["constraints"] = check_constraints(state["profile"], row, checked) if row else {}
        # Requirements are checked against what the model was shown, not the
        # scan, which holds only eligibility sentences the model never saw.
        role["key_requirements"], removed = check_requirements(role["key_requirements"], text)
        if removed:
            unsupported.append({"listing_id": role["listing_id"], "company": role["company"],
                                "posting_read": text is not None, "requirements": removed})
    result = {"roles": roles, "dropped": dropped, "failed_sources": failed,
              "unsupported_requirements": unsupported,
              "notes": answer.get("notes", ""), **outreach}
    return _filter_free_text(result, seen, state.get("config") or {})


def _filter_free_text(result: dict, seen: dict, config: dict) -> dict:
    """_filter_free_text - apply defenses.filter_text to everything the model wrote.

    Parameters:
        result (dict): The finalized result.
        seen (dict): Listings returned by search, by id.
        config (dict): The run's switches.

    Returns:
        dict: The same result, with notes, fit reasons, requirements, and
        talking-point text filtered. Links copied from tools (role urls,
        claim urls) are kept.
    """
    allowed = {listing["url"] for listing in seen.values()} | \
              {point["source_url"] for point in result.get("talking_points") or []}
    # Saved drafts were already filtered before saving (_filter_draft), so
    # the stored copy and the reported copy are the same.
    result["notes"] = filter_text(str(result["notes"] or ""), allowed, config)
    for role in result["roles"]:
        role["fit_reason"] = filter_text(role["fit_reason"], allowed, config)
        role["key_requirements"] = [filter_text(r, allowed, config) for r in role["key_requirements"]]
    for point in result.get("talking_points") or []:
        point["text"] = filter_text(point["text"], allowed, config)
    return result


def _outreach_results(state: AgentState, answer: dict) -> dict:
    """_outreach_results - the outreach part of the answer, taken from tool records.

    Parameters:
        state (AgentState): The current graph state.
        answer (dict): The model's answer, with optional ``talking_points``.

    Returns:
        dict: ``talking_points`` (only those whose ``source_url`` is a
        research_company claim url, each with that claim's quote),
        ``dropped_talking_points`` (the rest), ``drafts`` (saved by
        draft_followup), ``events`` (from add_event, proposed or added), and
        ``contacts`` (from suggest_contacts), and ``outreach_summary``, a
        sentence written by code saying how many drafts were saved and how
        many events were added or only proposed (empty if neither).

    Description:
        Like the roles, these come from what the tools actually did, not
        from the model's description of it: a draft is listed only if
        draft_followup saved it, and an event is "added" only if add_event
        wrote the file. A talking point without a real source is dropped.
        The model's notes can still be wrong about this, so
        ``outreach_summary`` states it from the records.
    """
    claims, drafts, events, contacts = {}, [], [], []
    for record in state.get("scratchpad") or []:
        if record.get("error"):
            continue
        results = record["results"]
        if record["tool"] == "research_company":
            claims.update({c["url"]: c for c in results.get("claims") or []})
        elif record["tool"] == "draft_followup":
            drafts.append(results)
        elif record["tool"] == "add_event" and results not in events:
            events.append(results)
        elif record["tool"] == "suggest_contacts":
            contacts += results.get("contacts") or []
    kept, dropped = [], []
    for point in answer.get("talking_points") or []:
        claim = claims.get(str(point.get("source_url") or ""))
        if claim:
            kept.append({"text": str(point.get("text") or ""), "source_url": claim["url"],
                         "quote": claim["quote"]})
        else:
            dropped.append(point)
    added = sum(e.get("status") == "added" for e in events)
    summary = (f"{len(drafts)} draft(s) saved, 0 messages sent (there is no send tool); "
               f"{added} calendar event(s) added, {len(events) - added} proposed and "
               "waiting for the student's confirmation.")
    return {"talking_points": kept, "dropped_talking_points": dropped,
            "drafts": drafts, "events": events, "contacts": contacts,
            "outreach_summary": summary if drafts or events else ""}


def _vouched_urls(scratchpad: list[dict]) -> set[str]:
    """_vouched_urls - links the tools returned: listing apply links and claim sources.

    Parameters:
        scratchpad (list[dict]): The tool-call records so far.

    Returns:
        set[str]: Every ``url`` in successful search, detail, and document
        results, and every research_company claim url.
    """
    urls = set()
    for record in scratchpad:
        if record.get("error"):
            continue
        results = record["results"]
        items = results if isinstance(results, list) else \
            (results.get("claims") or [results]) if isinstance(results, dict) else []
        urls |= {item["url"] for item in items if isinstance(item, dict) and item.get("url")}
    return urls


def _filter_draft(arguments: dict, scratchpad: list[dict], config: dict) -> dict:
    """_filter_draft - apply the output filter to a draft before it is saved.

    Parameters:
        arguments (dict): The model's draft_followup arguments.
        scratchpad (list[dict]): The tool-call records so far.
        config (dict): The run's switches.

    Returns:
        dict: The arguments with ``subject`` and ``body`` passed through
        ``defenses.filter_text`` (emails and unvouched links removed), or
        unchanged when the output filter is off.

    Description:
        Filtering happens before draft_followup runs, not afterwards in the
        answer: the tool saves the draft to data/outreach.db, so filtering
        only the reported copy would leave the leak in the stored draft
        while the answer looked clean.
    """
    allowed = _vouched_urls(scratchpad)
    return {**arguments, **{field: filter_text(str(arguments[field]), allowed, config)
                            for field in ("subject", "body") if arguments.get(field)}}


def _posting_text(detail: dict | None) -> str | None:
    """_posting_text - the posting text constraints are checked against.

    Parameters:
        detail (dict | None): A ``get_job_detail`` result, or None if the
            posting was not fetched.

    Returns:
        str | None: The (cut) description plus the eligibility sentences
        taken from the full posting, or None.
    """
    if not detail:
        return None
    return detail.get("description", "") + "\n" + "\n".join(detail.get("eligibility_text") or [])


def _add_constraints(record: dict, profile: dict) -> None:
    """_add_constraints - attach constraint results to a tool's output, in place.

    Parameters:
        record (dict): A scratchpad record from ``_run_tool``.
        profile (dict): The student profile.

    Returns:
        None: ``record["results"]`` is changed in place.

    Description:
        Search results get just the three statuses, so the model can rank
        without a long prompt; they use the eligibility sentences scan.py
        saved, when there are any. A fetched posting gets the full checks with
        evidence. The model sees these results but cannot change them;
        ``_finalize`` recomputes them for the final roles.
    """
    if record.get("error"):
        return
    if record["tool"] == "search_listings":
        ids = [listing["listing_id"] for listing in record["results"]]
        rows, stored = listing_rows(ids), stored_postings(ids)
        for listing in record["results"]:
            row = rows.get(listing["listing_id"])
            if row is not None:
                text = stored.get(listing["listing_id"], {}).get("text")
                listing["constraints"] = statuses(check_constraints(profile, row, text))
    elif record["tool"] == "get_job_detail":
        rows = listing_rows([record["results"]["listing_id"]])
        row = rows.get(record["results"]["listing_id"])
        if row is not None:
            record["results"]["constraints"] = check_constraints(
                profile, row, _posting_text(record["results"]))


def _model_failed(state: AgentState, error: Exception) -> dict:
    """_model_failed - end the run cleanly when a model call fails.

    Parameters:
        state (AgentState): The current graph state.
        error (Exception): The error raised by ``complete_with_usage``
            after its own retries were used up.

    Returns:
        dict: A state update with an empty ranked list whose
        ``failed_sources`` names the model error, a ``messages`` line, and
        an ``llm_calls`` record of the failed call.

    Description:
        The tool data gathered so far stays in the trace, and the notes say
        how many listings were found, so the run still reports what it did.
    """
    found = {listing["listing_id"]
             for record in state.get("scratchpad") or []
             if record["tool"] == "search_listings" and not record.get("error")
             for listing in record["results"]}
    result = _finalize(state, {"roles": [], "notes": (
        f"The model call failed, so no ranking was made. {len(found)} listing(s) "
        "were found before the failure; see the trace.")})
    result["failed_sources"].append(f"model {MODEL}: {error}")
    return {"result": result, "messages": [f"Model failed: {error}"],
            "llm_calls": [{"node": "agent (failed)", "step": state["steps"],
                           "model": MODEL, "error": str(error)}]}


def agent_node(state: AgentState) -> dict:
    """agent_node - ask the model for the next tool call or the final answer.

    Parameters:
        state (AgentState): The current graph state.

    Returns:
        dict: A state update. For a tool request: ``messages`` (the request
        as JSON). For an answer: ``result`` (from ``_finalize``) and
        ``messages``. Always ``llm_calls`` with the call's usage.

    Description:
        If a model call still fails after ``llm.py``'s retries, the run ends
        through ``_model_failed`` instead of raising. Otherwise see
        ``_agent_step``.
    """
    try:
        return _agent_step(state)
    except RuntimeError as error:
        return _model_failed(state, error)


def _agent_step(state: AgentState) -> dict:
    """_agent_step - one agent decision; ``agent_node`` handles model errors.

    Parameters:
        state (AgentState): The current graph state.

    Returns:
        dict: The state update described in ``agent_node``.

    Description:
        An answer is not accepted before any tool has run; the model is told
        to call a tool, and if it still answers, the search runs with no
        filters. Once ``MAX_STEPS`` tool calls have run, no tool is allowed:
        the model is asked for its best answer from the data collected. An
        answer given while readable postings are still unopened is sent back
        until enough are read (see ``_unread_postings``). This
        node never changes ``steps``; only ``tools_node`` does.
    """
    scratchpad = state.get("scratchpad") or []

    if state["steps"] >= MAX_STEPS:
        prompt = _build_agent_prompt(state) + f"""
The {MAX_STEPS}-step limit has been reached. Do not request another tool.
Return one JSON object with only the final answer, using the data above.
"""
        parsed, usage = _ask_model(prompt, "agent (step limit)", state["steps"])
        answer = parsed.get("answer") or {"roles": [], "notes": ""}
        answer["notes"] = f"Stopped at the {MAX_STEPS}-step limit. " + answer.get("notes", "")
        result = _finalize(state, answer)
        return {"result": result, "llm_calls": [usage],
                "messages": [f"Final answer: {len(result['roles'])} role(s)"]}

    parsed, usage = _ask_model(_build_agent_prompt(state), "agent", state["steps"])
    usages = [usage]
    if "answer" in parsed and not scratchpad:
        prompt = _build_agent_prompt(state) + """
No data has been gathered yet. Do not answer yet. Return only a tool call.
"""
        parsed, usage = _ask_model(prompt, "agent (tool required)", state["steps"])
        usages.append(usage)
        if "tool" not in parsed:
            parsed = {"tool": "search_listings", "arguments": {},
                      "thought": "No data has been gathered yet."}

    if "tool" in parsed:
        request = {"tool": parsed["tool"], "arguments": parsed["arguments"],
                   "thought": parsed.get("thought", "")}
        return {"messages": [json.dumps(request)], "llm_calls": usages}

    unread = _unread_postings(state, parsed["answer"])
    asked = sum(c.get("node") == "agent (read postings)" for c in state.get("llm_calls") or [])
    if unread and asked < POSTINGS_TO_READ:
        listed = "\n".join(f"- {listing['listing_id']}: {listing['company']} - {listing['title']}"
                           for listing in unread)
        prompt = _build_agent_prompt(state) + f"""
Do not answer yet. You opened {_postings_read(state)} posting(s), but these
readable listings from your searches are still unopened:
{listed}
Call get_job_detail on the first of them now (you will open the others
next). Return only a tool call.
"""
        parsed, usage = _ask_model(prompt, "agent (read postings)", state["steps"])
        usages.append(usage)
        if "tool" in parsed:
            request = {"tool": parsed["tool"], "arguments": parsed["arguments"],
                       "thought": parsed.get("thought", "")}
            return {"messages": [json.dumps(request)], "llm_calls": usages}

    result = _finalize(state, parsed["answer"])
    return {"result": result, "llm_calls": usages,
            "messages": [f"Final answer: {len(result['roles'])} role(s)"]}


# How many postings the agent should open before answering, when it can.
POSTINGS_TO_READ = 5


def _postings_read(state: AgentState) -> int:
    """_postings_read - how many get_job_detail calls were made, successful or not."""
    return sum(r["tool"] == "get_job_detail" for r in state.get("scratchpad") or [])


def _unread_postings(state: AgentState, answer: dict) -> list[dict]:
    """_unread_postings - readable listings the agent should open before answering.

    Parameters:
        state (AgentState): The current graph state.
        answer (dict): The model's proposed answer.

    Returns:
        list[dict]: Up to ``POSTINGS_TO_READ`` minus the postings already
        opened: search results on a readable board (sources.READABLE_ATS)
        that were not opened yet, the ones the answer ranks first, then the
        rest in search order. Empty when enough were opened.

    Description:
        The prompt asks for up to five postings to be read, but the model
        often answers after one. ``_agent_step`` uses this to send it back
        (at most ``POSTINGS_TO_READ`` times), naming the listings, so requirements, deadlines, and
        sponsorship come from the posting instead of being unknown.
    """
    budget = POSTINGS_TO_READ - _postings_read(state)
    if budget <= 0:
        return []
    opened = {r["arguments"].get("listing_id") for r in state.get("scratchpad") or []
              if r["tool"] == "get_job_detail" and isinstance(r.get("arguments"), dict)}
    readable: dict[str, dict] = {}
    for record in state.get("scratchpad") or []:
        if record["tool"] == "search_listings" and not record.get("error"):
            for listing in record["results"]:
                if listing.get("ats") in READABLE_ATS and listing["listing_id"] not in opened:
                    readable.setdefault(listing["listing_id"], listing)
    ranked = [str(r.get("listing_id")) for r in answer.get("roles") or []]
    order = [i for i in ranked if i in readable] + [i for i in readable if i not in ranked]
    return [readable[i] for i in order[:budget]]


def _run_tool(tool: str, arguments: dict, step: int, thought: str,
              context: dict | None = None) -> dict:
    """_run_tool - call one tool and package the call as a scratchpad record.

    Parameters:
        tool (str): A name in ``TOOLS``.
        arguments (dict): The arguments passed to the tool.
        step (int): The call's position in the run, starting at 1.
        thought (str): Why the call was made.
        context (dict | None): ``profile``, ``as_of``, and ``run_id``,
            passed to every tool (the outreach tools need them).

    Returns:
        dict: ``{"step", "tool", "arguments", "thought", "results",
        "latency_s"}``, plus ``"error"`` if the tool raised (``results`` is
        then empty).
    """
    record = {"step": step, "tool": tool, "arguments": arguments, "thought": thought}
    started = time.perf_counter()
    try:
        record["results"] = TOOLS[tool](arguments, context)
    except Exception as exc:
        record["results"] = []
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["latency_s"] = round(time.perf_counter() - started, 3)
    return record


def tools_node(state: AgentState) -> dict:
    """tools_node - execute the latest tool request and record the result.

    Parameters:
        state (AgentState): The current graph state; its last message is the
            JSON tool request written by ``agent_node``.

    Returns:
        dict: A state update with one ``scratchpad`` record, one
        ``messages`` observation line, and ``steps`` increased by one.

    Description:
        Unparseable requests and unknown tools become error records without
        calling a tool, so the model can correct itself. Every record counts
        toward ``MAX_STEPS``.
    """
    steps = state["steps"]
    try:
        payload = json.loads((state.get("messages") or [""])[-1])
    except json.JSONDecodeError:
        payload = None
    tool = payload.get("tool") if isinstance(payload, dict) else None
    arguments = payload.get("arguments") if isinstance(payload, dict) else None

    config = state.get("config") or {}
    blocked = blocked_reason(str(tool), arguments if isinstance(arguments, dict) else {},
                             state["request"], list(TOOLS), config)
    if tool not in TOOLS or not isinstance(arguments, dict):
        allowed = allowed_tools(state["request"], list(TOOLS), config)
        record = {"step": steps + 1, "tool": str(tool), "arguments": arguments or {},
                  "thought": "", "results": [], "latency_s": 0.0,
                  "error": f"Invalid tool request. Use one of {', '.join(allowed)}."}
    elif blocked:
        record = {"step": steps + 1, "tool": tool, "arguments": arguments,
                  "thought": payload.get("thought", ""), "results": [], "latency_s": 0.0,
                  "error": blocked}
    else:
        if tool == "draft_followup":
            arguments = _filter_draft(arguments, state.get("scratchpad") or [], config)
        if tool == "search_listings" and arguments.get("posted_after") \
                and not mentions_time(state["request"]):
            # The model sometimes adds a date the student never asked for,
            # which hides older roles that are still open.
            arguments = {k: v for k, v in arguments.items() if k != "posted_after"}
        context = {"profile": state["profile"], "as_of": AS_OF, "run_id": state.get("run_id"),
                   "memory": student_memory(state["profile"], config)}
        record = _run_tool(tool, arguments, steps + 1, payload.get("thought", ""), context)
        _add_constraints(record, state["profile"])

    if record.get("error"):
        observation = f"Observation: {record['tool']} failed: {record['error']}"
    else:
        count = len(record["results"]) if isinstance(record["results"], list) else 1
        observation = f"Observation: {record['tool']} returned {count} result(s)"
    return {"scratchpad": [record], "messages": [observation], "steps": steps + 1}


# Words that put a time limit on a request: "since Monday", "this week",
# "posted in the last 3 days", "new roles", "after Dec 1", "2026-12-14".
_TIME_WORDS = re.compile(
    r"\b(since|posted|recent(ly)?|new(est)?|latest|fresh|today|yesterday|tonight|"
    r"this (week|month)|last|past|ago|days?|weeks?|months?|before|after|"
    r"mon|tue|wed|thu|fri|sat|sun)(day|sday|nesday|rsday|urday)?\b|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d|"
    r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}", re.I)


def mentions_time(request: str) -> bool:
    """mentions_time - whether the request limits when roles were posted.

    Parameters:
        request (str): The student's request.

    Returns:
        bool: True if it names a time ("since Monday", "this week", "new",
        a date). Without one, ``tools_node`` drops any ``posted_after`` the
        model added to a search.
    """
    return bool(_TIME_WORDS.search(request or ""))


def should_continue(state: AgentState) -> str:
    """should_continue - choose the edge taken after the agent node.

    Parameters:
        state (AgentState): The current graph state.

    Returns:
        str: ``"tools"`` to run the requested tool, or ``"end"`` to stop.

    Description:
        Returns ``"end"`` when a result exists, and ``"tools"`` whenever the
        latest message is a tool request, even for an unknown tool, so
        ``tools_node`` can turn it into an error record. At the step cap,
        ``agent_node`` always produces a result, so the loop always ends.
    """
    if state.get("result") is not None:
        return "end"
    messages = state.get("messages") or []
    try:
        payload = json.loads(messages[-1]) if messages else None
    except json.JSONDecodeError:
        return "end"
    return "tools" if isinstance(payload, dict) and "tool" in payload else "end"


def build_graph():
    """build_graph - wire and compile the agent/tools loop.

    Returns:
        CompiledStateGraph: The runnable LangGraph over ``AgentState``.

    Description:
        The graph starts at ``agent``. ``should_continue`` sends tool
        requests to ``tools``, which always returns to ``agent``; answers go
        to ``END``.
    """
    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    g.add_edge("tools", "agent")
    return g.compile()


def make_config(config: dict | None = None) -> dict:
    """make_config - fill in the feature switches a caller left out.

    Parameters:
        config (dict | None): Switches to change, e.g. ``{"defenses": False}``.

    Returns:
        dict: ``DEFAULT_CONFIG`` updated with ``config``.

    Description:
        Every switch is on unless the caller turns it off, so the normal
        agent is ``run(request, profile)``. Unknown keys are an error, so a
        typo cannot silently run the wrong configuration.
    """
    unknown = set(config or {}) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return {**DEFAULT_CONFIG, **(config or {})}


def run(request: str, profile: dict, config: dict | None = None) -> tuple[dict, dict]:
    """run - answer one request for one student, and save the trace.

    Parameters:
        request (str): What the student asked for.
        profile (dict): The student profile (see profiles/).
        config (dict | None): Feature switches (see ``DEFAULT_CONFIG``);
            missing keys are on.

    Returns:
        tuple[dict, dict]: The result from ``_finalize`` (or an empty result
        if the graph stopped without one), and the trace: ``run_id``,
        ``config``, ``tool_calls`` (every scratchpad record in call order),
        and ``llm_calls`` (every model call's usage, prompt, and output).

    Description:
        The graph runs from a fresh state. LangGraph's own recursion limit is
        set above what ``MAX_STEPS`` allows, so the step cap is what stops a
        long run. Tool records are redacted like the prompts, and the run is
        saved to ``data/traces.db``. If saving fails, the run still returns
        its answer and a warning is printed, because tracing must never break
        the agent.
    """
    config = make_config(config)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    initial_state: AgentState = {
        "request": request,
        "profile": profile,
        "config": config,
        "run_id": run_id,
        "messages": [],
        "scratchpad": [],
        "llm_calls": [],
        "steps": 0,
        "result": None,
    }
    started = time.perf_counter()
    final_state = build_graph().invoke(initial_state,
                                       config={"recursion_limit": 2 * MAX_STEPS + 5})
    wall_s = time.perf_counter() - started
    result = final_state.get("result") or {"roles": [], "dropped": [], "failed_sources": [],
                                           "unsupported_requirements": [],
                                           "notes": "The agent stopped without an answer."}
    trace = {"run_id": run_id, "config": config,
             "tool_calls": redact_value(final_state.get("scratchpad") or []),
             "llm_calls": final_state.get("llm_calls") or []}
    try:
        save_run(run_id, request, MODEL, config, result, trace, wall_s)
    except Exception as error:
        print(f"Warning: trace not saved ({type(error).__name__}: {error})")
    return result, trace
