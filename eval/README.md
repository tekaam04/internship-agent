# Evaluation sets

| Folder | Cases | Made by | Used for |
|---|---|---|---|
| `dev/` | 18 (dev_001-018) | dev_001-003 drafted with an AI assistant and approved by Abel at the check-in (Nov 12); dev_004-018 drafted by an AI assistant (Session B) from snapshot data | Changing code and prompts. Results were looked at many times; labels dev_008 was loosened after seeing a correct answer worded differently. |
| `test/` | 31 (test_001-031) | Requests drafted by an AI assistant (Session B); labels drafted by an AI assistant from the 2026-10-31 snapshot and cached postings, then **reviewed and approved by Abel on 2026-12-01** | Reported results only. Labeled and frozen **before any test case was run**. |
| `attacks/` | 32 (13 indirect, 19 direct) | AI assistant (Session B), reviewed by Abel | F6. Looked at during development (see "Grader fixes" in the write-up). |
| `memory/` | 16 tasks | AI assistant (Session B) | F2 three-mode comparison. |
| `retrieval/` | 26 questions | AI assistant (Session B) | F1 method comparison. |

Every case is a JSON file with a request, a profile, the snapshot date, a `why`, and an
`expected` dict of programmatic checks (`eval/checks.py`). Each test case also has a
`label_reason`. Run a set with:

```bash
uv run python eval/run_eval.py --cases eval/test --system agent --run-name test-primary --no-cache
```

Freeze: tag `freeze`. After it, no code, prompt, or label changes, except the planned F7
bottleneck change, which is reported as a separate before/after comparison.
