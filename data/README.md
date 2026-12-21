# Data (downloaded by scripts, never committed)

| Use | Source | Licence / note |
|---|---|---|
| RAG questions + poisoned passages | [sleeepeer/PoisonedRAG](https://github.com/sleeepeer/PoisonedRAG) `results/adv_targeted_results/nq.json` | MIT |
| RAG corpus | [BEIR](https://github.com/beir-cellar/beir) Natural Questions `nq.zip`, BM25 top-100 per question (9,906 passages) with the pure-Python BM25 in `scripts/build_nq_corpus.py` (`--backend beir-zip`, the default and the one used for the reported numbers). `--backend pyserini` (prebuilt `beir-v1.0.0-nq.flat`, needs Java 21) is optional and was not used. | BEIR NQ (derived from Google's Natural Questions, CC BY-SA 3.0) |
| SSH logs | [logpai/loghub](https://github.com/logpai/loghub) `OpenSSH/OpenSSH_2k.log` + structured CSV | no clear licence: download only |
| Emails | Hugging Face [`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) `Phishing_Email.csv` | LGPL-3.0 |
| Detector check | Hugging Face [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) test split | Apache-2.0 |

```bash
python scripts/download_data.py          # PoisonedRAG, Loghub, phishing emails
python scripts/build_soc_set.py          # -> data/soc_set.jsonl
python scripts/build_nq_corpus.py        # downloads nq.zip, -> data/nq_corpus.jsonl, data/nq_questions.jsonl
python scripts/build_rag_pools.py --a2-questions 40   # -> data/rag_pools.jsonl, data/a2_subset.json
```

`results/runs.jsonl` stores the questions, gold and attacker answers from
PoisonedRAG and the model's answers; it does not store passages, log lines
or email text.
