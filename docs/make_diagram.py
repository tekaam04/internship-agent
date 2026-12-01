"""
make_diagram.py - draw the "how one request moves through the agent" figure.

    uv run --with matplotlib python docs/make_diagram.py      # writes docs/flow.png

Read left to right: (1) the student asks; (2) the model decides the next
step, (3) code checks it is allowed, (4) a tool runs on real data, and steps
2-4 repeat; then (5) code checks the answer and (6) the student gets it.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "flow.png"
fig, ax = plt.subplots(figsize=(16.5, 7.0))
ax.set_xlim(0, 16.5)
ax.set_ylim(0, 7.0)
ax.axis("off")

BLUE, YELLOW, GREEN, PURPLE, RED = "#E3EEFA", "#FFF2CC", "#E2F3E5", "#EFE5F8", "#FCE4E4"
BOTTOM, H = 2.6, 2.6        # bottom and height of the main row of steps
MID = BOTTOM + H / 2


def step(x, w, number, title, lines, color, files):
    """Draw one numbered step in the main row."""
    ax.add_patch(FancyBboxPatch((x, BOTTOM), w, H, boxstyle="round,pad=0.04,rounding_size=0.15",
                                fc=color, ec="#555", lw=1.3))
    ax.add_patch(Circle((x + 0.3, BOTTOM + H - 0.3), 0.21, fc="#333", ec="none"))
    ax.text(x + 0.3, BOTTOM + H - 0.3, str(number), ha="center", va="center", fontsize=12,
            color="white", weight="bold")
    ax.text(x + 0.6, BOTTOM + H - 0.3, title, ha="left", va="center", fontsize=11.5,
            weight="bold")
    ax.text(x + 0.15, BOTTOM + H - 0.72, "\n".join(lines), ha="left", va="top", fontsize=9.4,
            linespacing=1.45)
    ax.text(x + w - 0.1, BOTTOM + 0.1, files, ha="right", va="bottom", fontsize=7.5,
            color="#666", style="italic")


def arrow(x1, y1, x2, y2, rad=0.0, color="#333", lw=2.0):
    """Draw an arrow, optionally curved."""
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, lw=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))


def label(x, y, text, size=9.4, bold=False, color="#333"):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color,
            style="normal" if bold else "italic", weight="bold" if bold else "normal")


label(8.25, 6.8, "How one request moves through the agent (read left to right)", 15, True, "#000")

# The loop frame around steps 2-4, with its label at the bottom.
ax.add_patch(FancyBboxPatch((2.8, 1.35), 7.55, 4.0, boxstyle="round,pad=0.05,rounding_size=0.25",
                            fc="#FAFAFA", ec="#999", lw=1.3, linestyle=(0, (5, 4)), zorder=0))
label(6.57, 1.52, "THE LOOP: repeats until the model gives its answer (at most 25 tool steps)",
      9.5, True, "#555")

step(0.1, 2.35, 1, "You ask", [
    "a request in plain words,",
    "e.g. “quant internships",
    "near me that sponsor",
    "visas”",
    "+ your profile"], BLUE, "run_agent.py")
step(3.0, 2.35, 2, "Model decides", [
    "Gemini reads the",
    "request, profile,",
    "memory, and results",
    "so far, then picks a",
    "tool, or answers"], YELLOW, "graph.py")
step(5.6, 2.2, 3, "Safety check", [
    "code checks: is this",
    "tool allowed for this",
    "request? calendar",
    "write confirmed?",
    "if not: blocked"], GREEN, "defenses.py")
step(8.05, 2.15, 4, "Tool runs", [
    "search listings",
    "open a posting",
    "search postings (F1)",
    "remember a fact (F2)",
    "research, draft, event"], GREEN, "tools.py")
step(10.65, 2.85, 5, "Code checks answer", [
    "links, dates, companies",
    "  copied from the tools",
    "  (never invented)",
    "roles no tool found: dropped",
    "eligibility: pass / fail / ?"], RED, "graph.py, constraints.py")
step(13.95, 2.45, 6, "You get", [
    "ranked roles with",
    "link, deadline,",
    "fit reason, eligibility",
    "+ drafts / events",
    "+ trace of every step"], BLUE, "runs/, traces.db")

arrow(2.45, MID, 3.0, MID)      # 1 -> 2
arrow(5.35, MID, 5.6, MID)      # 2 -> 3
arrow(7.8, MID, 8.05, MID)      # 3 -> 4
arrow(13.5, MID, 13.95, MID)    # 5 -> 6
arrow(9.1, BOTTOM, 4.2, BOTTOM, rad=-0.18)   # 4 -> back to 2
label(6.65, 1.88, "the tool's result goes back to step 2, marked as untrusted data")
arrow(4.2, BOTTOM + H, 11.6, BOTTOM + H, rad=-0.22)   # 2 -> 5 when the model answers
label(7.9, 6.2, "when the model answers, the loop ends and goes to step 5")

# Data the tools read, under the loop.
label(6.57, 0.98, "Real data the tools read", 10, True, "#000")
for i, (name, desc) in enumerate([("Listings", "SimplifyJobs, Oct 31 (17,605)"),
                                  ("Postings & pages", "Greenhouse + GitHub, cached"),
                                  ("Memory & drafts", "your facts; drafts never sent")]):
    x = 2.85 + i * 2.5
    ax.add_patch(FancyBboxPatch((x, 0.08), 2.4, 0.68, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc=PURPLE, ec="#777", lw=1))
    ax.text(x + 1.2, 0.55, name, ha="center", fontsize=9, weight="bold")
    ax.text(x + 1.2, 0.25, desc, ha="center", fontsize=7.6)

plt.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"wrote {OUT}")
