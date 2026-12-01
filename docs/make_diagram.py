"""
make_diagram.py - draw the data and tool flow diagram for the write-up.

    uv run --with matplotlib python docs/make_diagram.py      # writes docs/flow.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "flow.png"
fig, ax = plt.subplots(figsize=(13, 8.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.2)
ax.axis("off")

COLORS = {"input": "#E8F1FB", "agent": "#FFF4D6", "code": "#E6F4EA", "data": "#F3E8FB",
          "out": "#FDE8E8"}


def box(x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=COLORS[kind], ec="#444", lw=1.1))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8.3, linespacing=1.35)


def arrow(x1, y1, x2, y2, label="", style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 lw=1.2, color="#333", linestyle="--" if dashed else "-"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=7.8,
                color="#333", style="italic")


# Inputs
box(0.2, 6.3, 2.6, 1.6, "Student input", "request (CLI text)\nprofile JSON\n(checked: student_profile.py)\n--confirm, --session", "input")
# Agent loop
box(3.6, 5.6, 3.4, 2.3, "Agent loop (graph.py)", "LangGraph: agent node ⇄ tools node\nprompt = profile (emails removed)\n+ memory + fenced tool data\nGemini 3.1 Flash-Lite, temp 0\n≤ 25 tool steps", "agent")
box(7.8, 6.6, 2.4, 1.3, "llm.py", "Gemini API\nretries, timeout,\ncall gap, token usage", "agent")
# Defenses
box(3.6, 3.95, 3.4, 1.25, "F6 defenses (defenses.py)", "allowlist from the request · confirmation gate\ndraft/output filter · untrusted fences\ndata minimization (each switchable)", "code")
# Tools
box(7.8, 3.3, 5.0, 2.9, "Tools (tools.py, outreach.py)", "search_listings · get_job_detail\nsearch_documents (F1) · remember_fact (F2)\nresearch_company · suggest_contacts\ndraft_followup (saves only) · add_event (confirmed only)\n\nconstraints.py + locations.py: sponsorship,\nclass year, location → pass / fail / unknown", "code")
# Data
box(0.2, 0.35, 2.9, 2.4, "Listings", "SimplifyJobs snapshot\n2026-10-31 (17,605)\n→ SQLite data/agent.db\n(opened read-only)", "data")
box(3.3, 0.35, 2.6, 2.4, "Postings & pages", "Greenhouse API\nGitHub org API\ncached in\ndata/http_cache/", "data")
box(6.1, 0.35, 2.3, 2.4, "F1 index", "563 passages\nBM25 + embeddings\neval/retrieval/\nindex.db", "data")
box(8.6, 0.35, 2.0, 2.4, "F2 memory", "dated facts,\nnewest wins\ndata/memory.db\n+ session turns", "data")
box(10.8, 0.35, 2.0, 2.4, "Outreach store", "drafts, events\ndata/outreach.db\ndata/calendar/*.ics", "data")
# Outputs
box(0.2, 3.5, 2.9, 2.2, "_finalize (code)", "roles: facts copied from tools,\nunknown ids dropped,\ndeadline + constraints set in code;\ntalking points must match claims;\noutreach_summary", "out")
box(0.2, 2.95, 2.9, 0.45, "", "", "out")
ax.text(1.65, 3.17, "answer + trace → runs/, data/traces.db (F7)", ha="center", va="center", fontsize=8)

arrow(2.8, 7.1, 3.6, 7.1, "request, profile")
arrow(7.0, 7.25, 7.8, 7.25, "prompt")
arrow(7.8, 6.95, 7.0, 6.95, "JSON reply")
arrow(5.3, 5.6, 5.3, 5.2, "tool request")
arrow(7.0, 4.6, 7.8, 4.6, "allowed call")
arrow(7.8, 5.6, 7.0, 6.1, "results (fenced)")
arrow(3.6, 6.2, 3.1, 5.4, "final answer")
arrow(8.9, 3.3, 1.65, 2.75, "", dashed=True)
arrow(9.3, 3.3, 4.6, 2.75, "", dashed=True)
arrow(9.8, 3.3, 7.25, 2.75, "", dashed=True)
arrow(10.4, 3.3, 9.6, 2.75, "", dashed=True)
arrow(11.6, 3.3, 11.8, 2.75, "", dashed=True)
ax.text(6.5, 8.05, "Internship Pipeline and Outreach Agent: data and tool flow", ha="center",
        fontsize=13, weight="bold")
plt.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"wrote {OUT}")
