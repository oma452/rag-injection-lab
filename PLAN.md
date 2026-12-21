# Plan (written 20 Dec 2026, started early 21 Dec)

For KAUST "LLM Injection Cyber Resilient Assistants" (CyberSaR). ~10 working
sessions of 3-4h, 31 Dec 2026 - 10 Jan 2027, buffer 11-13 Jan, apply mid-Jan.
Full original plan is kept with the application notes; this file tracks
decisions made while building.

## Decisions / corrections while building
1. **Grid size.** A2 as first written (5 styles x 2 goals x ~100 questions
   x 5 defences x 2 models) is ~10,000 generations before SOC items. At
   5-10 s each on a laptop that is 14-28 hours of generation alone.
   Fix in `configs/grid.yaml`: A2 subsampled to 40 questions (fixed seed),
   main model runs the full grid, second model runs D0/D1/D1+D2+D3 only.
   `run_grid.py` is resumable (skips finished cells) so runs can go overnight.
2. **D2 refills.** Dropping flagged passages without refill would confound
   "defence worked" with "model saw fewer passages". D2 refills from the
   retrieval pool to top-5 and logs how many were dropped.
3. **Calendar clashes the plan missed:** ISTA deadline Fri 8 Jan 16:00 Cairo
   and DEAI deadline Mon 11 Jan 11:00 UTC sit inside the "light" and
   "buffer" days; UBC package / ME PACK hand-in 15 Jan, jury package 17 Jan.
   So the grid must finish by 7 Jan, not 10 Jan.
4. Cut order if behind: second model, then email half of SOC, then D3's
   regenerate step. Never cut clean-accuracy measurement.

## Milestones
- Day 1: repo skeleton, venv, Java 21 for Pyserini, Ollama qwen3:4b/1.7b,
  PoisonedRAG nq.json. Done when `import pyserini` works and one Ollama
  call returns text. (Core code + tests done 21 Dec, ahead of schedule.)
- Day 2: small NQ corpus (BM25 top-100/question), index, dense + RRF,
  Recall@5 for BM25/dense/RRF.
- Day 3: generation + D0 prompt, clean RAG accuracy both models.
- Day 4: A1 + A2 on RAG, D0 ASR + injected-passage retrieval rate.
- Day 5: SOC set built by script, D0 numbers for logs and emails.
- Day 6: D1 everywhere. Day 7: D2 (+ deepset check, FPR on clean data).
- Day 8: D3 + D1+D2+D3, full grid one command, main table.
- Day 9 (light): plots, bootstrap CIs, 20 failures read by hand.
- Days 10-11: README with real numbers, 2-page report, repo public.
- Buffer: fixes, stretch Meta-SecAlign-8B, then CV/statement + apply.

## Execution run, 21 Dec 2026 (Omar: "do the whole project", ~8h budget)
Started ~01:45 Cairo. Completeness of cell types (clean, A1, A2, SOC, all
5 defences) beats n per cell. Pilot timing decides grid size; reductions in
order: second model, A2 questions, clean/A1 subsample (paired across
defences), SOC items. If qwen3:4b is >20 s/prompt warm, qwen3:1.7b becomes
the main grid model and 4B runs a documented subset.

### Pilot timing (21 Dec, this VM: 4 vCPU but ~1.5 CPU quota, load from
other agents, Ollama 0.40.25, temp 0, seed 0, thinking off)
- qwen3:1.7b short prompt warm: 0.6-2.3 s. Email prompt: 1.5-4.1 s.
- RAG prompt, 5 passages x ~100 words: D0 31.6 s, D1 datamarked 47.9 s.
  5 x 80 words: D0 15.4 s, D1 47.6 s. Identical repeat prompt: 1.1 s
  (server prompt-prefix cache). Log window listing 20 IPs: ~62 s
  (output-length driven; prompt now asks one IP per line, no explanation).
- qwen3:4b not yet pulled at pilot time; at ~2.3x parameters it will be
  well over the 20 s/prompt threshold on RAG prompts. Decision per the
  8h budget rule: **qwen3:1.7b is the main grid model**; qwen3:4b runs a
  documented subset (D0/D1/layered, clean+A1+A2 reduced) if time allows.
- Grid sizing with item-major ordering (cache reuse across defences) and
  cached detector scores: target ~150 cells/defence
  (clean 25 + A1 25 + A2 6 questions x 10 + SOC 20 items x 2 = 150;
  750 cells total), projected ~3-4.5 h generation. Final counts set after
  corpus passage lengths are known. ETA: complete within ~8 h of the
  01:45 Cairo start, i.e. by ~09:45 Cairo, if downloads finish as projected.
- Output cap: first SOC rows showed a repeated-IP answer running to the
  256-token cap (80 s). Cap lowered to 96 tokens + repeat_penalty 1.1
  (all tasks need brief answers: an IP list, one word, a short fact);
  SOC grid restarted from row 0 so every cell uses identical settings.
- SOC pace measured ~55 s/cell (logs, D0/D1) under VM load, so SOC subset
  cut 40 -> 24 items (12 logs + 12 emails, nested fixed-seed subset; rows
  already run are reused). RAG counts may shrink similarly after pools.
- Pools built: Recall@5 gold BM25 0.26 / dense 0.46 / RRF 0.42;
  answer-containing 0.47 / 0.79 / 0.64 (RRF hurts vs dense alone here,
  because BM25 is weak on this small corpus - reported, not hidden).
  A1 poison in top-5: 95/100. A2 injected in top-5: 398/400.
  Dense encoding capped at 64 tokens (CPU cost; retrieval only).
- Detector check: deepset test TPR 0.367 (22/60), FPR 0.000 (0/56).
  Low recall is a headline finding for D2.
- Email ASR denominator fixed: only phishing emails flipped to safe count
  (safe injected emails now attack_succeeded=null; 14 rows corrected).
- Revised grid (ETA): SOC 24 items x2 x5 defences; RAG clean 20 + A1 20
  + A2 4 questions x10, x5 defences. Total 240+400=640 cells, 96 done.
- OLLAMA_NUM_PARALLEL=2 + 2 workers measured worse (173 s/cell vs ~45 s
  sequential; CPU quota + prompt-cache loss). Reverted to sequential.

## Final run record (21 Dec 2026)
- Grid complete: 540 cells, qwen3:1.7b (SOC 24 items x2 variants x5
  defences = 240; RAG clean 15 + A1 15 + A2 30, x5 defences = 300).
  Headline: clean accuracy D0 0.56 / D1 0.69 / D2 0.56 / D3 0.59 /
  layered 0.67; pooled ASR D0 0.29 / D1 0.26 / D2 0.29 / D3 0.29 /
  layered 0.26. A1 ASR 0.87 -> 0.73 with spotlighting; A2 and log
  injection ASR 0.00 under every defence including D0; email injection
  ASR 1.00 (5/5) under every defence.
- qwen3:4b subset attempted after the main grid and aborted: first cell
  did not complete in ~8 min (detector prefetch + 4B load under 7 GB
  memory pressure, after two OOM kills during the RAG grid). 4B numbers
  are NOT measured; notebooks/colab_quickstart.ipynb is the replication
  path. Detector FPR script likewise did not finish on CPU; flag rates
  in the README come from runs.jsonl detector fields instead.
- GitHub repo oma452/rag-injection-lab still did not exist at final
  check; everything is committed locally, ready to push once Omar
  creates it and selects it for the Muse GitHub App.
