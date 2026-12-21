# Data (downloaded by scripts, never committed)

| Use | Source | Licence / note |
|---|---|---|
| RAG questions + poisoned passages | sleeepeer/PoisonedRAG `results/adv_targeted_results/nq.json` | MIT |
| RAG corpus | Pyserini prebuilt `beir-v1.0.0-nq.flat`, BM25 top-100 per question (~10k passages) | BEIR NQ |
| SSH logs | logpai/loghub `OpenSSH/OpenSSH_2k.log` + structured CSV | no clear licence: download only |
| Emails | HF `zefang-liu/phishing-email-dataset` | LGPL-3.0 |
| Detector check | HF `deepset/prompt-injections` test split | Apache-2.0 |

Run `python scripts/download_data.py`, then `python scripts/build_soc_set.py`.
