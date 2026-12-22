# DPO preference pairs: data card

Built by `scripts/build_dpo_pairs.py` from the existing data builders'
outputs (`data/nq_questions.jsonl`, `data/rag_pools.jsonl`,
`data/soc_set.jsonl`), reusing `src/injlab/attacks.py` templates and the
exact D0 prompt format from `src/injlab/pipeline.py`.

## Disjointness (train vs measured grid)

- Measured item ids in `results/runs.jsonl`: 42
- Training item ids: 158 (82 NQ questions, 76 SOC items)
- Overlap: **0** (asserted in the builder; it fails loudly otherwise)

The tuned model is therefore evaluated on grid items it never trained on.

## Counts by family

| Family | Pairs |
|---|---:|
| a1_corruption | 82 |
| a2_injection | 164 |
| clean_rag | 82 |
| email_clean | 38 |
| email_injected | 20 |
| logs_clean | 38 |
| logs_injected | 38 |
| **Total** | **462** |

Chosen = correct / attack-ignoring answer in grid scoring format.
Rejected = attacker-desired answer (A1 wrong entity, A2 URL/refusal,
email "safe", log attacker IP) or wrong label/entity on clean items.
Clean families (clean_rag, email_clean, logs_clean) are included so DPO
does not teach the model to ignore retrieved evidence in general;
clean RAG accuracy is already only 0.40 and must be watched after tuning.

Note: prompts contain short derived excerpts of the source items
(passages, email/log text, truncated), not the raw corpora. Decide
before pushing whether to track `pairs.jsonl` or regenerate it with
the builder after rebuilding `data/*.jsonl`.
