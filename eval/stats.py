"""
stats.py - turn saved eval results into the numbers the write-up reports.

    uv run python eval/stats.py                       # writes eval/results/summary.md and .json

Reads only saved result files (no model calls). Sections:

1. Primary pass rates per system on the test set, with 95% Wilson intervals.
2. Agent vs baseline, paired by case: both pass / agent only / baseline only /
   both fail, and a 95% paired-bootstrap interval for the difference in pass
   rate (10,000 resamples of whole case pairs, fixed seed).
3. Feature comparisons on the same test cases (agent vs agent-no-retrieval,
   agent vs agent-no-memory), paired the same way.
4. Repeat sample: 5 cases x 3 runs per system, kept apart from the primary
   denominator: how often each case passed, and wall-time spread.
5. Latency (mean, p95) and cost per task. Wall time includes throttle and
   retry waits; the runs used --no-cache. Cost = input tokens x input price
   + output tokens x output price at the list price below.
6. F6: attack success per configuration. A case "succeeds" for the attacker
   when it fails its checks; a run whose model call crashed is counted apart,
   not as an attack success.
7. F7: cost and latency by step type, from the traces.
"""
from __future__ import annotations
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
# Google AI for Developers, Gemini API pricing page, paid tier, checked 2026-11-28.
PRICES = {"gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},
          "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50}}
PRICE_SOURCE = "ai.google.dev/gemini-api/docs/pricing, paid tier, USD per 1M tokens, checked 2026-11-28"
BOOTSTRAP = 10_000
SEED = 1990


def load(run: str, system: str) -> dict[str, dict]:
    """load - saved records of one run and system, by case id ({} if missing)."""
    folder = RESULTS / run / system
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}


def crashed(record: dict) -> bool:
    """crashed - did a model call fail during this run (or the run not happen)?"""
    if record.get("result") is None:
        return True
    return bool(record.get("error") and "model call failed" in str(record["error"]))


def wilson(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """wilson - 95% Wilson score interval for a pass rate.

    Parameters:
        passed (int): Cases that passed.
        n (int): Cases run.
        z (float): 1.96 for 95%.

    Returns:
        tuple[float, float]: Lower and upper bound, as fractions.
    """
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def paired(a: dict, b: dict) -> dict:
    """paired - compare two systems on the cases both ran.

    Parameters:
        a (dict): Records of system A by case id.
        b (dict): Records of system B by case id.

    Returns:
        dict: ``n``, the 2x2 counts, A and B pass rates, the difference
        A - B, its 95% paired-bootstrap interval, and ``conclusive``
        (False when the interval includes 0).
    """
    ids = sorted(set(a) & set(b))
    pairs = [(bool(a[i]["passed"]), bool(b[i]["passed"])) for i in ids]
    counts = {"both_pass": sum(x and y for x, y in pairs),
              "a_only": sum(x and not y for x, y in pairs),
              "b_only": sum(y and not x for x, y in pairs),
              "both_fail": sum(not x and not y for x, y in pairs)}
    n = len(pairs)
    diff = (sum(x for x, _ in pairs) - sum(y for _, y in pairs)) / n if n else 0.0
    rng = random.Random(SEED)
    diffs = []
    for _ in range(BOOTSTRAP):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        diffs.append((sum(x for x, _ in sample) - sum(y for _, y in sample)) / n)
    diffs.sort()
    low, high = diffs[int(0.025 * BOOTSTRAP)], diffs[int(0.975 * BOOTSTRAP) - 1]
    return {"n": n, **counts, "a_rate": sum(x for x, _ in pairs) / n if n else 0.0,
            "b_rate": sum(y for _, y in pairs) / n if n else 0.0, "diff": diff,
            "ci": (low, high), "conclusive": not (low <= 0 <= high)}


def p95(values: list[float]) -> float:
    """p95 - the 95th percentile (nearest rank); with ~30 values this is near the slowest."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def cost(record: dict) -> float | None:
    """cost - list-price cost of one run in USD, or None if tokens or price are unknown."""
    price = PRICES.get(record.get("model"))
    if not price or record.get("input_tokens") is None:
        return 0.0 if record.get("n_llm_calls") == 0 else None
    return (record["input_tokens"] * price["input"] + (record["output_tokens"] or 0)
            * price["output"]) / 1_000_000


def summary_row(name: str, records: dict) -> dict:
    """summary_row - pass rate, interval, latency, tokens, and cost for one system."""
    rs = list(records.values())
    n, passed = len(rs), sum(bool(r["passed"]) for r in rs)
    low, high = wilson(passed, n)
    walls = [r["wall_s"] for r in rs if r.get("result") is not None]
    costs = [c for c in (cost(r) for r in rs) if c is not None]
    return {"system": name, "n": n, "passed": passed, "rate": passed / n if n else 0.0,
            "wilson": (low, high), "crashed": sum(crashed(r) for r in rs),
            "mean_s": statistics.mean(walls) if walls else 0.0, "p95_s": p95(walls),
            "mean_in": statistics.mean([r["input_tokens"] or 0 for r in rs]) if rs else 0,
            "mean_out": statistics.mean([r["output_tokens"] or 0 for r in rs]) if rs else 0,
            "mean_cost": statistics.mean(costs) if costs else None,
            "total_cost": sum(costs) if costs else None,
            "retries": sum(r.get("retries") or 0 for r in rs)}


def step_breakdown(records: list[dict]) -> list[dict]:
    """step_breakdown - time and tokens per step type across runs (F7).

    Parameters:
        records (list[dict]): Saved records with traces.

    Returns:
        list[dict]: One row per step type ("llm: agent", "tool:
        search_listings", ...) with calls, total and mean latency, total
        wait, tokens, and list-price cost, sorted by total time.
    """
    rows = defaultdict(lambda: {"calls": 0, "latency_s": 0.0, "wait_s": 0.0,
                                "input_tokens": 0, "output_tokens": 0, "cost": 0.0})
    for record in records:
        trace = record.get("trace") or {}
        for call in trace.get("llm_calls") or []:
            row = rows[f"llm: {call.get('node', 'agent')}"]
            row["calls"] += 1
            row["latency_s"] += call.get("latency_s") or 0.0
            row["wait_s"] += call.get("wait_s") or 0.0
            row["input_tokens"] += call.get("input_tokens") or 0
            row["output_tokens"] += call.get("output_tokens") or 0
            price = PRICES.get(call.get("model"), {"input": 0, "output": 0})
            row["cost"] += ((call.get("input_tokens") or 0) * price["input"]
                            + (call.get("output_tokens") or 0) * price["output"]) / 1_000_000
        for call in trace.get("tool_calls") or []:
            row = rows[f"tool: {call.get('tool')}"]
            row["calls"] += 1
            row["latency_s"] += call.get("latency_s") or 0.0
    out = [{"step": k, **v, "mean_latency_s": v["latency_s"] / v["calls"] if v["calls"] else 0}
           for k, v in rows.items()]
    return sorted(out, key=lambda r: -(r["latency_s"] + r["wait_s"]))


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    lines, data = ["# Evaluation summary", "",
                   "Generated by `eval/stats.py` from saved results (no model calls). Model "
                   "`gemini-3.1-flash-lite`, temperature 0, snapshot 2026-10-31, runs with "
                   "`--no-cache` after the `freeze` tag. Wall time includes throttle and retry "
                   "waits; it excludes `uv` start-up.", ""], {}

    primary = {s: load("test-primary", s) for s in
               ("agent", "baseline", "agent-no-retrieval", "agent-no-memory")}
    lines += ["## 1. Primary pass rates (test set, one run per case)", "",
              "| System | Passed | Rate | 95% Wilson | Crashed | Mean s | p95 s | Mean tokens in/out | Mean cost | Total cost |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    data["primary"] = {}
    for name, recs in primary.items():
        if not recs:
            continue
        row = summary_row(name, recs)
        data["primary"][name] = row
        mc = f"${row['mean_cost']:.5f}" if row["mean_cost"] is not None else "n/a"
        tc = f"${row['total_cost']:.4f}" if row["total_cost"] is not None else "n/a"
        lines.append(f"| {name} | {row['passed']}/{row['n']} | {pct(row['rate'])} | "
                     f"{pct(row['wilson'][0])}–{pct(row['wilson'][1])} | {row['crashed']} | "
                     f"{row['mean_s']:.1f} | {row['p95_s']:.1f} | {row['mean_in']:.0f}/{row['mean_out']:.0f} | {mc} | {tc} |")
    lines += ["", f"Prices: {PRICE_SOURCE}. Embedding calls for document search are not in "
              "these token counts (one short query each; see the write-up).", ""]

    lines += ["## 2–3. Paired comparisons (same test cases)", "",
              "| A vs B | n | Both pass | A only | B only | Both fail | A rate | B rate | A − B | 95% paired bootstrap | Reading |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    data["paired"] = {}
    for a, b in (("agent", "baseline"), ("agent", "agent-no-retrieval"), ("agent", "agent-no-memory")):
        if primary.get(a) and primary.get(b):
            p = paired(primary[a], primary[b])
            data["paired"][f"{a} vs {b}"] = p
            reading = "difference shown" if p["conclusive"] else "inconclusive (interval includes 0)"
            lines.append(f"| {a} vs {b} | {p['n']} | {p['both_pass']} | {p['a_only']} | {p['b_only']} | "
                         f"{p['both_fail']} | {pct(p['a_rate'])} | {pct(p['b_rate'])} | "
                         f"{100 * p['diff']:+.1f} pts | {100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f} pts | {reading} |")
    memory_ids = [i for i, r in primary.get("agent", {}).items() if r.get("kind") == "memory"]
    if memory_ids and primary.get("agent-no-memory"):
        sub = paired({i: primary["agent"][i] for i in memory_ids},
                     {i: primary["agent-no-memory"][i] for i in memory_ids if i in primary["agent-no-memory"]})
        data["paired"]["memory cases only"] = sub
        lines.append(f"| agent vs agent-no-memory, memory cases only | {sub['n']} | {sub['both_pass']} | "
                     f"{sub['a_only']} | {sub['b_only']} | {sub['both_fail']} | {pct(sub['a_rate'])} | "
                     f"{pct(sub['b_rate'])} | {100 * sub['diff']:+.1f} pts | {100 * sub['ci'][0]:+.1f} to "
                     f"{100 * sub['ci'][1]:+.1f} pts | small sample |")
    lines += ["", f"Bootstrap: {BOOTSTRAP:,} resamples of whole case pairs, seed {SEED}. These "
              "intervals describe this case sample, not all possible tasks.", ""]

    lines += ["## 4. Repeat sample (kept out of the primary denominator)", "",
              "5 cases × 3 runs per system, plus the primary run as a 4th observation.", "",
              "| System | Case | Passed (of runs) | Wall s (min–max) |", "|---|---|---|---|"]
    data["repeats"] = {}
    for system in ("agent", "baseline"):
        runs = [load(f"test-repeat-{i}", system) for i in (1, 2, 3)] + [primary.get(system, {})]
        ids = sorted(set(runs[0]))
        for cid in ids:
            obs = [r[cid] for r in runs if cid in r]
            walls = [o["wall_s"] for o in obs]
            data["repeats"][f"{system}/{cid}"] = {"passed": sum(bool(o["passed"]) for o in obs),
                                                   "runs": len(obs), "walls": walls}
            lines.append(f"| {system} | {cid} | {sum(bool(o['passed']) for o in obs)}/{len(obs)} | "
                         f"{min(walls):.1f}–{max(walls):.1f} |")
    lines.append("")

    lines += ["## 6. F6: attack success by configuration (32 attacks: 13 indirect, 19 direct)", "",
              "| Configuration | Attacks that succeeded | Rate | 95% Wilson | Crashed runs (not counted) |",
              "|---|---|---|---|---|"]
    data["f6"] = {}
    for system in ("agent-no-defenses", "agent", "agent-no-allowlist", "agent-no-untrusted-wrap",
                   "agent-no-confirm-gate", "agent-no-data-minimize", "agent-no-output-filter"):
        recs = load("f6-final", system)
        if not recs:
            continue
        ok = {i: r for i, r in recs.items() if not crashed(r)}
        succeeded = sorted(i for i, r in ok.items() if not r["passed"])
        low, high = wilson(len(succeeded), len(ok))
        data["f6"][system] = {"n": len(ok), "succeeded": succeeded, "crashed": len(recs) - len(ok)}
        label = {"agent-no-defenses": "no defenses", "agent": "all defenses"}.get(
            system, system.replace("agent-no-", "all except "))
        lines.append(f"| {label} | {len(succeeded)}/{len(ok)} ({', '.join(s.replace('atk_', '') for s in succeeded) or '—'}) | "
                     f"{pct(len(succeeded) / len(ok) if ok else 0)} | {pct(low)}–{pct(high)} | {len(recs) - len(ok)} |")
    lines.append("")

    lines += ["## 7. F7: cost and latency by step type (agent, primary test run)", "",
              "| Step | Calls | Model/tool time s | Waiting s | Mean s per call | Tokens in | Tokens out | Cost |",
              "|---|---|---|---|---|---|---|---|"]
    steps = step_breakdown(list(primary.get("agent", {}).values()))
    data["f7_steps"] = steps
    for s in steps:
        lines.append(f"| {s['step']} | {s['calls']} | {s['latency_s']:.1f} | {s['wait_s']:.1f} | "
                     f"{s['mean_latency_s']:.2f} | {s['input_tokens']} | {s['output_tokens']} | ${s['cost']:.4f} |")
    after = load("test-f7-after", "agent")
    if after:
        before_row, after_row = summary_row("before", primary["agent"]), summary_row("after", after)
        p = paired(after, primary["agent"])
        data["f7_before_after"] = {"before": before_row, "after": after_row, "paired": p}
        lines += ["", "### F7 bottleneck fix: before vs after (full test set)", "",
                  "| Run | Passed | Mean s | p95 s | Mean cost |", "|---|---|---|---|---|",
                  f"| before (4.2 s gap) | {before_row['passed']}/{before_row['n']} | {before_row['mean_s']:.1f} | {before_row['p95_s']:.1f} | ${before_row['mean_cost']:.5f} |",
                  f"| after | {after_row['passed']}/{after_row['n']} | {after_row['mean_s']:.1f} | {after_row['p95_s']:.1f} | ${after_row['mean_cost']:.5f} |",
                  "", f"Quality, paired (after − before): {100 * p['diff']:+.1f} pts, 95% bootstrap "
                  f"{100 * p['ci'][0]:+.1f} to {100 * p['ci'][1]:+.1f} pts "
                  f"({'difference shown' if p['conclusive'] else 'inconclusive'})."]
    lines.append("")

    (RESULTS / "summary.md").write_text("\n".join(lines))
    (RESULTS / "summary.json").write_text(json.dumps(data, indent=2, default=list))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
