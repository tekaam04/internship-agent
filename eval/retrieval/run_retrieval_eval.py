"""
run_retrieval_eval.py - compare TF-IDF, BM25, embeddings, and hybrid on the F1 questions.

    uv run python eval/retrieval/run_retrieval_eval.py
    uv run python eval/retrieval/run_retrieval_eval.py --run-name f1-final

For every question in eval/retrieval/questions.json and every method, finds
the rank of the first correct ("gold") passage, then prints hit@1, hit@5,
and MRR@10 per method. The row "hybrid + company filter" searches only the
question's company, to show what the index's field filters add. Per-question
ranks are saved to eval/results/retrieval/<run_name>.json as evidence.
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import retrieval  # noqa: E402

QUESTIONS = ROOT / "eval" / "retrieval" / "questions.json"
RESULTS = ROOT / "eval" / "results" / "retrieval"
DEPTH = 10   # how far down the ranking to look for the gold passage


def gold_rank(hits: list[dict], gold: list[str]) -> int | None:
    """gold_rank - the 1-based rank of the first gold passage, or None if not in hits.

    Parameters:
        hits (list[dict]): Ranked passages from ``Index.search``.
        gold (list[str]): Passage ids that answer the question.

    Returns:
        int | None: The rank, or None when no gold passage was returned.
    """
    for hit in hits:
        if hit["passage_id"] in gold:
            return hit["rank"]
    return None


def summarize(ranks: list[int | None]) -> dict:
    """summarize - hit@1, hit@5, and MRR@10 for one method's ranks.

    Parameters:
        ranks (list[int | None]): The gold rank for each question.

    Returns:
        dict: ``n``, ``hit1`` and ``hit5`` (counts), and ``mrr`` (the
        mean of 1/rank, with 0 when the gold passage is not in the top 10).
    """
    return {"n": len(ranks),
            "hit1": sum(1 for r in ranks if r == 1),
            "hit5": sum(1 for r in ranks if r is not None and r <= 5),
            "mrr": round(sum(1 / r for r in ranks if r) / max(1, len(ranks)), 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare retrieval methods on the F1 questions.")
    parser.add_argument("--run-name", default=datetime.now().strftime("retrieval-%Y%m%d-%H%M%S"))
    args = parser.parse_args()

    questions = json.loads(QUESTIONS.read_text())["questions"]
    index = retrieval.Index()
    known = {p["passage_id"] for p in index.passages}
    missing = [(q["id"], g) for q in questions for g in q["gold"] if g not in known]
    if missing:
        sys.exit(f"gold passages not in the index (was the splitter changed?): {missing}")
    # Embed every question in one batch, so the searches below cost no extra calls.
    retrieval.embed_texts([q["question"] for q in questions], "RETRIEVAL_QUERY", index.conn)

    rows = [(m, m, {}) for m in retrieval.METHODS] + [("hybrid + company filter", "hybrid", "company")]
    per_question, table = [], {}
    for label, method, filter_field in rows:
        ranks = []
        for q in questions:
            filters = {"company": q["company"]} if filter_field and q["company"] else {}
            if filter_field and not q["company"]:
                filters = {"doc_type": "project"} if q["gold"][0].startswith("project:") else {}
            rank = gold_rank(index.search(q["question"], method, k=DEPTH, **filters), q["gold"])
            ranks.append(rank)
            per_question.append({"question_id": q["id"], "method": label, "gold_rank": rank})
        table[label] = summarize(ranks)

    n = len(questions)
    print(f"{n} questions, {len(index.passages)} passages | hit@k = gold passage in the top k\n")
    print(f"{'method':<26}{'hit@1':>10}{'hit@5':>14}{'MRR@10':>9}")
    for label, s in table.items():
        print(f"{label:<26}{s['hit1']:>4}/{n} {s['hit1'] / n:>4.0%}{s['hit5']:>7}/{n} {s['hit5'] / n:>4.0%}"
              f"{s['mrr']:>9.3f}")
    misses = [p for p in per_question if p["method"] == "hybrid" and (p["gold_rank"] or 99) > 5]
    if misses:
        print(f"\nhybrid misses at 5: {', '.join(f'{m['question_id']} (rank {m['gold_rank']})' for m in misses)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{args.run_name}.json"
    out.write_text(json.dumps({"run_date": date.today().isoformat(), "index": str(retrieval.INDEX_PATH.relative_to(ROOT)),
                               "embed_model": retrieval.EMBED_MODEL, "embed_dims": retrieval.EMBED_DIMS,
                               "hybrid_weight_bm25": retrieval.HYBRID_WEIGHT, "n_passages": len(index.passages),
                               "summary": table, "per_question": per_question}, indent=2))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
