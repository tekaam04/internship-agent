"""
retrieval.py - passage retrieval over postings, profile projects, and blog pages.

    uv run python retrieval.py build                 # split, embed, and save the index
    uv run python retrieval.py build --extra DIR     # also index cached blog pages in DIR
    uv run python retrieval.py search "does Sigma sponsor visas" --method hybrid
    uv run python retrieval.py search "python requirements" --company Point72

    from retrieval import search
    hits = search("visa sponsorship", method="hybrid", k=5, company="Sigma Computing")

Four ways to rank passages for a query:
    tfidf   cosine similarity of TF-IDF vectors (log tf, smoothed idf)
    bm25    Okapi BM25 (k1 = 1.5, b = 0.75)
    embed   cosine similarity of Gemini embeddings (gemini-embedding-001, 768 dims)
    hybrid  0.5 * bm25 + 0.5 * embed, each min-max scaled to 0..1 over the
            passages being searched

The saved index is one SQLite file, data/index.db: a ``passages``
table (text plus the fields used for filtering) and an ``embeddings`` table
keyed by a hash of the text, so passages and queries are embedded once and
never paid for again. TF-IDF and BM25 statistics are recomputed from the
saved passages when the index is loaded (a second or less; no model calls).
"""
from __future__ import annotations
import argparse
import array
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from db import connect
from sources import HTTP_CACHE, _GREENHOUSE_URL

ROOT = Path(__file__).parent
INDEX_PATH = ROOT / "data" / "index.db"
PROFILES = ROOT / "profiles"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768
EMBED_BATCH = 100
EMBED_GAP_S = float(os.environ.get("LLM_MIN_GAP", "0"))  # same spacing as llm.py
METHODS = ("tfidf", "bm25", "embed", "hybrid")
# Passage size limits, in words (see split_posting).
MAX_WORDS = 120
MIN_WORDS = 15
BM25_K1, BM25_B = 1.5, 0.75
HYBRID_WEIGHT = 0.5   # share of the hybrid score from BM25; the rest is embed
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#]*")
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or our
that the this to was we will with you your i my me do does can what which who how""".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS passages (
    passage_id TEXT PRIMARY KEY,
    doc_id TEXT,
    doc_type TEXT,
    company TEXT,
    listing_id TEXT,
    title TEXT,
    section TEXT,
    url TEXT,
    text TEXT,
    text_hash TEXT
);
CREATE TABLE IF NOT EXISTS embeddings (
    text_hash TEXT PRIMARY KEY,
    model TEXT,
    task TEXT,
    vector BLOB
);
"""


# ---------- splitting ----------

def _singular(token: str) -> str:
    """_singular - drop a plural "s" ("visas" -> "visa"), but not from "ss" or short words."""
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """tokenize - lowercase word tokens with common stopwords removed.

    Parameters:
        text (str): Any text.

    Returns:
        list[str]: Tokens of letters and digits (``+`` and ``#`` kept, so
        "c++" and "c#" survive), minus ``STOPWORDS``, with plurals made
        singular (``_singular``). No other stemming, so "sponsor" and
        "sponsorship" stay different words; that gap is what the
        embeddings are for.
    """
    return [_singular(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _is_heading(line: str) -> bool:
    """_is_heading - whether a posting line looks like a section heading.

    Description:
        A heading is a short line (at most 8 words) that is not a bullet
        and does not end like a sentence, e.g. "What You'll Do" or
        "Qualifications:".
    """
    words = line.split()
    return 0 < len(words) <= 8 and not line.startswith("- ") and not line.rstrip().endswith((".", ","))


def split_posting(text: str) -> list[tuple[str, str]]:
    """split_posting - split a posting's plain text into (section, body) passages.

    Parameters:
        text (str): Posting text from ``sources.html_to_text`` (one block
            per line, bullets start with "- ").

    Returns:
        list[tuple[str, str]]: ``(section heading, passage body)`` pairs in
        posting order.

    Description:
        The method, in three steps:
          1. Section split: a heading line (``_is_heading``) starts a new
             section, so a passage never mixes "Responsibilities" with
             "Qualifications".
          2. Size cap: a section longer than ``MAX_WORDS`` is cut at line
             boundaries into pieces of at most ``MAX_WORDS`` words (a single
             longer line is cut by words).
          3. Merge: a piece shorter than ``MIN_WORDS`` is joined to the next
             piece, so a lone heading or a one-line section is not its own
             passage.
    """
    sections, heading, lines = [], "Overview", []
    for line in (line.strip() for line in (text or "").splitlines()):
        if not line:
            continue
        if _is_heading(line):
            if lines:
                sections.append((heading, lines))
            heading, lines = line.rstrip(":"), []
        else:
            lines.append(line)
    if lines:
        sections.append((heading, lines))

    pieces = []
    for heading, lines in sections:
        current = []
        for line in lines:
            words = line.split()
            while len(words) > MAX_WORDS:      # one very long line
                if current:
                    pieces.append((heading, "\n".join(current)))
                    current = []
                pieces.append((heading, " ".join(words[:MAX_WORDS])))
                words = words[MAX_WORDS:]
            if len(" ".join(current).split()) + len(words) > MAX_WORDS:
                pieces.append((heading, "\n".join(current)))
                current = []
            current += [" ".join(words)] if words else []
        if current:
            pieces.append((heading, "\n".join(current)))

    merged = []
    for heading, body in pieces:
        if merged and len(merged[-1][1].split()) < MIN_WORDS:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + heading + "\n" + body)
        else:
            merged.append((heading, body))
    return merged


# ---------- documents ----------

def posting_docs() -> list[dict]:
    """posting_docs - every Greenhouse posting already in the HTTP cache, as documents.

    Returns:
        list[dict]: One dict per cached posting of an active listing, with
        ``doc_id``, ``doc_type`` ("posting"), ``company``, ``listing_id``,
        ``title``, ``url``, and plain ``text``.

    Description:
        No network calls: for each Greenhouse listing, the API URL that
        ``sources.greenhouse_job`` would fetch is rebuilt and the cache file
        is read only if it exists. So the corpus is exactly the postings the
        tools have already read (and that are committed with the snapshot).
    """
    from sources import html_to_text
    docs = []
    with connect() as conn:
        rows = conn.execute("SELECT id, company, url FROM listings "
                            "WHERE ats = 'greenhouse' AND active = 1").fetchall()
    for row in rows:
        match = _GREENHOUSE_URL.match(row["url"] or "")
        if not match:
            continue
        eu, board, job_id = match.groups()
        api_url = (f"https://boards-api{eu or ''}.greenhouse.io/v1/boards/"
                   f"{board}/jobs/{job_id}?content=true")
        path = HTTP_CACHE / f"{hashlib.sha256(api_url.encode()).hexdigest()}.json"
        if not path.exists():
            continue
        job = json.loads(path.read_text())["body"]
        if not isinstance(job, dict) or "title" not in job:
            continue
        docs.append({"doc_id": f"posting:{row['id']}", "doc_type": "posting",
                     "company": row["company"], "listing_id": row["id"], "title": job["title"],
                     "url": row["url"], "text": html_to_text(job.get("content", ""))})
    return docs


def profile_docs() -> list[dict]:
    """profile_docs - each project in each profile, plus profile .md/.txt files.

    Returns:
        list[dict]: Documents of ``doc_type`` "project". A project from a
        profile JSON is one short document ("<name>: <summary>"); a
        ``profiles/*.md`` or ``*.txt`` file (longer project write-ups, if
        added later) is one document split like a posting.
    """
    docs = []
    for path in sorted(PROFILES.glob("*.json")):
        if path.name == "template.json":   # placeholders, not a real student
            continue
        profile = json.loads(path.read_text())
        for project in profile.get("projects") or []:
            docs.append({"doc_id": f"project:{path.stem}:{project['name']}", "doc_type": "project",
                         "company": None, "listing_id": None, "title": project["name"],
                         "url": None, "text": f"{project['name']}: {project.get('summary', '')}"})
    for path in sorted(list(PROFILES.glob("*.md")) + list(PROFILES.glob("*.txt"))):
        docs.append({"doc_id": f"project:{path.stem}", "doc_type": "project", "company": None,
                     "listing_id": None, "title": path.stem, "url": None,
                     "text": path.read_text()})
    return docs


def folder_docs(folder: Path, doc_type: str = "blog") -> list[dict]:
    """folder_docs - documents saved as JSON files in a folder (e.g. cached blog pages).

    Parameters:
        folder (Path): A folder of ``*.json`` files, each a dict with
            ``text`` and optionally ``doc_id``, ``company``, ``title``, ``url``.
        doc_type (str): The type stored for filtering, default "blog".

    Returns:
        list[dict]: The documents.

    Description:
        This is the plug for blog posts: once ``research_company`` (A4)
        caches pages, point ``build --extra`` at that folder (or adapt this
        reader to its format). Nothing here fetches from the network.
    """
    docs = []
    for path in sorted(Path(folder).glob("*.json")):
        item = json.loads(path.read_text())
        docs.append({"doc_id": item.get("doc_id") or f"{doc_type}:{path.stem}", "doc_type": doc_type,
                     "company": item.get("company"), "listing_id": None,
                     "title": item.get("title") or path.stem, "url": item.get("url"),
                     "text": item.get("text") or ""})
    return docs


def to_passages(doc: dict) -> list[dict]:
    """to_passages - split one document into passage rows.

    Parameters:
        doc (dict): A document from one of the ``*_docs`` functions.

    Returns:
        list[dict]: Passage rows. ``passage_id`` is ``<doc_id>#<n>``. The
        indexed ``text`` starts with a header line (company, title,
        section), so a passage about "visa sponsorship" still matches a
        question that names the company.
    """
    rows = []
    for n, (section, body) in enumerate(split_posting(doc["text"]), start=1):
        header = " | ".join(x for x in (doc["company"], doc["title"], section) if x)
        text = f"{header}\n{body}"
        rows.append({"passage_id": f"{doc['doc_id']}#{n}", "doc_id": doc["doc_id"],
                     "doc_type": doc["doc_type"], "company": doc["company"],
                     "listing_id": doc["listing_id"], "title": doc["title"], "section": section,
                     "url": doc["url"], "text": text,
                     "text_hash": hashlib.sha256(text.encode()).hexdigest()})
    return rows


# ---------- embeddings ----------

def _pack(vector: list[float]) -> bytes:
    """_pack - store a vector as float32 bytes (4 bytes per number)."""
    return array.array("f", vector).tobytes()


def _unpack(blob: bytes) -> list[float]:
    """_unpack - read float32 bytes back into a list of floats."""
    return array.array("f", blob).tolist()


def _normalize(vector: list[float]) -> list[float]:
    """_normalize - scale a vector to length 1, so a dot product is the cosine."""
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def embed_texts(texts: list[str], task: str, conn: sqlite3.Connection) -> list[list[float]]:
    """embed_texts - Gemini embeddings for texts, read from or saved to the index.

    Parameters:
        texts (list[str]): Texts to embed.
        task (str): "RETRIEVAL_DOCUMENT" for passages, "RETRIEVAL_QUERY"
            for questions (Gemini embeds the two differently).
        conn (sqlite3.Connection): The open index database.

    Returns:
        list[list[float]]: One unit-length vector of ``EMBED_DIMS`` numbers
        per text, in order.

    Description:
        Only texts with no saved vector are sent, ``EMBED_BATCH`` per
        request, ``EMBED_GAP_S`` apart, with up to 4 attempts on errors.
        Vectors are saved under the hash of task + text, so a rebuild or a
        repeated question costs nothing. The client comes from
        ``llm._get_client`` so the API key is handled in one place.
    """
    from google.genai import types
    from llm import _get_client

    keys = [hashlib.sha256(f"{task}|{t}".encode()).hexdigest() for t in texts]
    saved = {row[0]: _unpack(row[1]) for row in conn.execute(
        f"SELECT text_hash, vector FROM embeddings WHERE model = ? AND text_hash IN "
        f"({','.join('?' * len(keys))})", [EMBED_MODEL, *keys])} if keys else {}
    missing = [(k, t) for k, t in zip(keys, texts) if k not in saved]
    config = types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIMS)
    for start in range(0, len(missing), EMBED_BATCH):
        batch = missing[start:start + EMBED_BATCH]
        for attempt in range(4):
            try:
                time.sleep(EMBED_GAP_S if start or attempt else 0)
                response = _get_client().models.embed_content(
                    model=EMBED_MODEL, contents=[t for _, t in batch], config=config)
                # The embedding API reports no token counts: about 4
                # characters per token, marked as an estimate.
                from usage import record
                record(EMBED_MODEL, sum(len(t) for _, t in batch) // 4, 0,
                       kind="embed", estimated=True)
                break
            except Exception as error:
                if attempt == 3:
                    raise RuntimeError(f"embedding failed: {str(error)[:160]}") from error
                time.sleep(5 * 2 ** attempt)
        for (key, _), item in zip(batch, response.embeddings):
            vector = _normalize(list(item.values))
            saved[key] = vector
            conn.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                         (key, EMBED_MODEL, task, _pack(vector)))
        conn.commit()
    return [saved[k] for k in keys]


# ---------- building and loading ----------

def build_index(extra_folders: list[Path] | None = None, path: Path = INDEX_PATH) -> int:
    """build_index - split every document, embed new passages, and save the index.

    Parameters:
        extra_folders (list[Path] | None): Folders of cached blog pages
            (see ``folder_docs``).
        path (Path): The index file.

    Returns:
        int: The number of passages in the index.

    Description:
        The passages table is replaced on every build; the embeddings table
        is kept, so only new or changed passages are sent to Gemini.
    """
    docs = posting_docs() + profile_docs()
    for folder in extra_folders or []:
        docs += folder_docs(folder)
    rows = [p for doc in docs for p in to_passages(doc)]

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    with conn:
        conn.execute("DELETE FROM passages")
        conn.executemany("INSERT INTO passages VALUES (:passage_id, :doc_id, :doc_type, :company, "
                         ":listing_id, :title, :section, :url, :text, :text_hash)", rows)
    embed_texts([r["text"] for r in rows], "RETRIEVAL_DOCUMENT", conn)
    conn.close()
    return len(rows)


class Index:
    """Index - the saved passages with TF-IDF, BM25, and embedding scorers.

    Description:
        ``Index()`` loads every passage and its embedding from the index
        file, then computes document frequencies and lengths once. Searches
        after that need no model call except embedding the query (saved
        after the first time it is asked).
    """

    def __init__(self, path: Path = INDEX_PATH):
        """__init__ - load the passages and build the lexical statistics.

        Parameters:
            path (Path): The index file written by ``build_index``.
        """
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run: uv run python retrieval.py build")
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.passages = [dict(r) for r in self.conn.execute(
            "SELECT * FROM passages ORDER BY passage_id")]
        vectors = {r["text_hash"]: r["vector"] for r in self.conn.execute(
            "SELECT text_hash, vector FROM embeddings WHERE task = 'RETRIEVAL_DOCUMENT'")}
        self.vectors = []
        for p in self.passages:
            key = hashlib.sha256(f"RETRIEVAL_DOCUMENT|{p['text']}".encode()).hexdigest()
            self.vectors.append(_unpack(vectors[key]) if key in vectors else None)

        self.tokens = [tokenize(p["text"]) for p in self.passages]
        self.tf = [Counter(t) for t in self.tokens]
        self.df = Counter(term for counts in self.tf for term in counts)
        self.n = len(self.passages)
        self.avg_len = sum(len(t) for t in self.tokens) / max(1, self.n)
        self.idf_tfidf = {t: math.log((1 + self.n) / (1 + df)) + 1 for t, df in self.df.items()}
        self.idf_bm25 = {t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                         for t, df in self.df.items()}
        self.tfidf_norms = [math.sqrt(sum(((1 + math.log(c)) * self.idf_tfidf[t]) ** 2
                                          for t, c in counts.items())) or 1.0
                            for counts in self.tf]

    def _allowed(self, filters: dict) -> list[int]:
        """_allowed - positions of passages whose fields equal every given filter."""
        wanted = {k: v for k, v in filters.items() if v is not None}
        return [i for i, p in enumerate(self.passages)
                if all(str(p.get(k) or "").lower() == str(v).lower() for k, v in wanted.items())]

    def score_tfidf(self, query: str, positions: list[int]) -> dict[int, float]:
        """score_tfidf - cosine of log-tf * idf vectors of the query and each passage."""
        q = Counter(tokenize(query))
        qvec = {t: (1 + math.log(c)) * self.idf_tfidf[t] for t, c in q.items() if t in self.idf_tfidf}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        return {i: sum(w * (1 + math.log(self.tf[i][t])) * self.idf_tfidf[t]
                       for t, w in qvec.items() if t in self.tf[i]) / (qnorm * self.tfidf_norms[i])
                for i in positions}

    def score_bm25(self, query: str, positions: list[int]) -> dict[int, float]:
        """score_bm25 - Okapi BM25 of the query terms in each passage."""
        terms = [t for t in tokenize(query) if t in self.idf_bm25]
        scores = {}
        for i in positions:
            length_norm = BM25_K1 * (1 - BM25_B + BM25_B * len(self.tokens[i]) / self.avg_len)
            scores[i] = sum(self.idf_bm25[t] * self.tf[i][t] * (BM25_K1 + 1)
                            / (self.tf[i][t] + length_norm)
                            for t in terms if t in self.tf[i])
        return scores

    def score_embed(self, query: str, positions: list[int]) -> dict[int, float]:
        """score_embed - cosine of the query's Gemini embedding with each passage's."""
        qvec = embed_texts([query], "RETRIEVAL_QUERY", self.conn)[0]
        return {i: sum(a * b for a, b in zip(qvec, self.vectors[i]))
                for i in positions if self.vectors[i] is not None}

    def search(self, query: str, method: str = "hybrid", k: int = 5, **filters) -> list[dict]:
        """search - the top-k passages for a query.

        Parameters:
            query (str): The question or search text.
            method (str): One of ``METHODS``.
            k (int): How many passages to return.
            **filters: Field filters, any of ``company``, ``doc_type``,
                ``listing_id``, ``doc_id`` (exact match, case-insensitive).

        Returns:
            list[dict]: Passages best first, each with its fields plus
            ``score`` and ``rank``.

        Description:
            ``hybrid`` scales the BM25 and embedding scores of the filtered
            passages to 0..1 each (min-max), then adds them with weight
            ``HYBRID_WEIGHT``. Scaling is needed because BM25 scores and
            cosines are on different scales. Reciprocal rank fusion was
            tried first and dropped: it rewards passages ranked fairly high
            by both methods, so a passage that only the embeddings find (a
            question saying "sponsor visas" when the posting says "visa
            sponsorship") fell from rank 1 to rank 18.
            Lexical methods skip passages sharing no word with the query.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        positions = self._allowed(filters)
        if method == "hybrid":
            bm25 = _minmax(self.score_bm25(query, positions))
            embed = _minmax(self.score_embed(query, positions))
            scores = {i: HYBRID_WEIGHT * bm25.get(i, 0.0) + (1 - HYBRID_WEIGHT) * embed.get(i, 0.0)
                      for i in set(bm25) | set(embed)}
        else:
            scores = getattr(self, f"score_{method}")(query, positions)
        if method in ("tfidf", "bm25"):
            scores = {i: v for i, v in scores.items() if v > 0}
        top = sorted(scores, key=lambda i: (-scores[i], self.passages[i]["passage_id"]))[:k]
        return [{**self.passages[i], "score": round(scores[i], 5), "rank": r}
                for r, i in enumerate(top, start=1)]


def _minmax(scores: dict[int, float]) -> dict[int, float]:
    """_minmax - rescale scores so the lowest is 0 and the highest is 1.

    Parameters:
        scores (dict[int, float]): passage position -> score.

    Returns:
        dict[int, float]: The same keys with scaled values (all 0 if every
        score is equal).
    """
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    span = (high - low) or 1.0
    return {i: (v - low) / span for i, v in scores.items()}


_INDEX: Index | None = None


def search(query: str, method: str = "hybrid", k: int = 5, **filters) -> list[dict]:
    """search - search the saved index (loaded once per process).

    Parameters:
        query (str): The question or search text.
        method (str): "tfidf", "bm25", "embed", or "hybrid".
        k (int): How many passages to return.
        **filters: ``company``, ``doc_type``, ``listing_id``, or ``doc_id``.

    Returns:
        list[dict]: See ``Index.search``.
    """
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX.search(query, method=method, k=k, **filters)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or search the passage index.")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--extra", type=Path, nargs="*", default=[],
                       help="folders of cached blog pages to index too")
    find = sub.add_parser("search")
    find.add_argument("query")
    find.add_argument("--method", default="hybrid", choices=METHODS)
    find.add_argument("-k", type=int, default=5)
    find.add_argument("--company")
    find.add_argument("--doc-type")
    args = parser.parse_args()

    if args.command == "build":
        print(f"indexed {build_index(args.extra)} passages into {INDEX_PATH.relative_to(ROOT)}")
        return
    for hit in search(args.query, args.method, args.k, company=args.company, doc_type=args.doc_type):
        first = hit["text"].splitlines()[1] if "\n" in hit["text"] else hit["text"]
        print(f"{hit['rank']}. {hit['score']:.4f}  {hit['passage_id']}\n   {first[:140]}")


if __name__ == "__main__":
    main()
