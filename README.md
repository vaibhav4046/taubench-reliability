# taubench-reliability

[![tests](https://github.com/vaibhav4046/taubench-reliability/actions/workflows/tests.yml/badge.svg)](https://github.com/vaibhav4046/taubench-reliability/actions/workflows/tests.yml)

Can a small local model become a more *reliable* customer-service agent on
[tau2-bench](https://github.com/sierra-research/tau2-bench) without task-specific tricks?
This repo tries two domain-agnostic fixes on the retail domain, tunes them on a dev split,
and reports a single held-out test run. Everything runs on one laptop GPU with no paid API.

**Result in one sentence:** on 20 held-out tau2-bench retail tasks (k=2), with a local
qwen3.5:4b model as agent, user simulator and judge, four domain-agnostic working rules in
the system prompt raised pass^2 from 0.200 to 0.350 (pass^1 0.375 to 0.450), while a
same-model "check every write" verifier made the agent worse on dev (pass^1 0.433 to 0.233)
and was dropped. The test gain is 4 tasks better vs. 2 worse, so it is a direction, not a
statistically significant result.

## Problem

tau-bench ([Yao et al., 2024](https://arxiv.org/abs/2406.12045)) showed that tool-using
agents are inconsistent: the chance of solving the *same* task on every one of k tries
(pass^k) falls fast as k grows. tau2-bench ([Barres et al., 2025](https://arxiv.org/abs/2506.07982))
keeps that metric. For a deployed agent, pass^k matters more than pass^1, because a customer
does not get to retry.

## Method

* **Benchmark:** tau2-bench at commit `768f3d8`, retail domain. Reward = final database state
  matches the goal state AND natural-language assertions pass (tau2's retail reward basis).
* **Model:** qwen3.5:4b (4.2B params, GGUF Q4_K_M) served by llama.cpp's `llama-server`
  (the build bundled with Ollama), CUDA, 2 slots x 16k context, temperature 0, thinking off,
  `max_tokens` 768. The same model plays the **agent**, the **user simulator** and the
  **NL-assertion judge**. Hardware: RTX 3050 6 GB laptop GPU.
* **Split:** tau2 ships an official retail train/test split (`split_tasks.json`, 74/40).
  `scripts/make_split.py` (seed 2026) samples **dev = 15 tasks from train** and
  **test = 20 tasks from test**. Fixes were tuned on dev only. The test set was run exactly
  once per arm, after the final config was frozen. I did not read test-task conversations
  while tuning.
* **Trials:** k = 2 per task, seed 300, concurrency 2. pass^k uses tau2's own `pass_hat_k`.
* **Rule:** keep a fix only if it improves dev pass^k. No task-specific rules, no copying of
  expected actions.

### The fixes (`agent/guarded_agent.py`, switched by `GUARD_FIXES`)

| Name | What it does |
|---|---|
| `prompt` | Appends four general `<working_rules>` to the system prompt: track every user request until done; compare every attribute of every candidate when picking by attributes; look in already-retrieved data before asking the user; do exactly the requested action, never a bigger substitute. Written from the dev failure taxonomy, not from any task. |
| `verify` | Before any WRITE tool call (tool type comes from tau2's `@is_tool` decorator), a second call to the same model reviews it against the policy and transcript. If rejected, the call is not executed; the agent sees "BLOCKED ... <reason>" and tries again (max 2 times). |
| `retry` | If the model emits a tool call whose arguments are not valid JSON (an episode-ending crash in tau2), resample at temperature 0.7, up to 2 more times. |

## Results

All numbers come from `results/*/results.json` via `scripts/summarize.py`
(copied into `results/summary.json`).

| Split | Arm | Tasks x k | pass^1 | pass^2 | DB-only pass^1 | DB-only pass^2 | Infra errors |
|---|---|---|---|---|---|---|---|
| dev | baseline (`llm_agent`) | 15 x 2 | 0.433 | 0.200 | 0.433 | 0.200 | 1 |
| dev | v1: `prompt,verify` | 15 x 2 | 0.233 | 0.067 | 0.233 | 0.067 | 1 |
| dev | v2: `prompt,retry` (**final**) | 15 x 2 | 0.600 | 0.400 | 0.600 | 0.400 | 0 |
| **test** | baseline (`llm_agent`) | 20 x 2 | **0.375** | **0.200** | 0.425 | 0.250 | 0 |
| **test** | final: `prompt,retry` | 20 x 2 | **0.450** | **0.350** | 0.475 | 0.400 | 0 |

"DB-only" ignores the NL-assertion judge (which is the 4B model itself) and scores only the
final database state. It moves the same way.

Per test task (successes out of 2), final vs. baseline: 4 tasks better (40, 51, 68, 86),
2 worse (38, 74), 14 the same. Exact two-sided sign test on those 6: p = 0.69. Simulations
solved: 15/40 to 18/40.

The JSON-retry never fired in the dev-v2 or test-final runs (0 resamples), so its effect is
unmeasured; the gain comes from the prompt rules.

### Where the variance comes from

The agent, the user simulator and the judge all run at temperature 0 (`scripts/run_arm.sh`,
line 8). The only non-zero temperature is the JSON-retry resample (0.7), which never fired.
So the trial-to-trial differences behind pass^k do not come from sampling. The likely main
source is llama.cpp batching nondeterminism: the server runs 2 parallel slots
(`-np 2` in `scripts/start_server.ps1`) with concurrency 2, and which requests share a batch
changes the floating-point results. This was not measured directly. It limits what pass^k
means here: it measures consistency under this serving setup, not under sampled decoding.
A rerun at temperature > 0 with k = 4 is future work.

## Failure taxonomy

`scripts/taxonomy.py` gives every failed simulation one rule-based label (no LLM), from the
agent's write calls vs. the task's expected write actions:

| Label | dev base | dev v1 | dev v2 | test base | test final |
|---|---|---|---|---|---|
| transfer to human | 2 | 5 | 2 | 10 | 7 |
| no write at all | 5 | 11 | 1 | 4 | 4 |
| right tool, wrong arguments | 7 | 5 | 8 | 3 | 3 |
| wrong / extra tool | 0 | 0 | 0 | 5 | 4 |
| incomplete (correct writes, some missing) | 2 | 1 | 1 | 3 | 4 |
| infra error (malformed tool JSON) | 1 | 1 | 0 | 0 | 0 |
| **failed sims** | **17** | **23** | **12** | **25** | **22** |

Reading the dev-baseline failures by hand (`scripts/failures.py`): most "wrong arguments"
cases were the wrong product variant (e.g. the right lamp in the wrong colour), and several
"no write" cases started with the 4B user simulator inventing details (a fake order ID or
address) that the agent could not match.

**Why the verifier failed.** In v1 the "no write" and "transfer" counts jump (5 to 11, 2 to 5).
The 4B verifier rejected calls the user had already confirmed (e.g. a cancellation with
one of the two allowed reasons), and the agent then often gave up or handed off. Its own
handoff summaries say things like "the system is blocking the modification". (Block
counts were not logged, so this comes from reading the dev transcripts, not a tally.) A verifier is only useful if it is more accurate than the agent it checks;
here it was the same small model.

## Cost

$0 in API spend: every call went to the local server. Wall-clock time per run:
dev baseline 83.8 min, dev v1 119.0 min, dev v2 57.4 min, test baseline 43.6 min,
test final 50.9 min (`results/runinfo.txt`); about 5.9 GPU-hours in total. Times depend on
other load on the laptop, so do not read them as a latency comparison.

## Limitations

* **Small and noisy.** 15 dev and 20 test tasks, k = 2, one seed. The test difference is not
  statistically significant.
* **One 4B model plays all three roles.** User-simulator mistakes and judge mistakes are in
  both arms, but they add noise and these numbers are not comparable to the tau2 leaderboard
  (full task set, stronger models, a stronger user simulator).
* **Dev set was looked at closely.** The working rules were written after reading dev
  failures. They are generic, but the dev numbers for v2 are optimistic for that reason; only
  the test row is a fair estimate.
* **Verifier prompt mentions airline fields.** The `verify` prompt in
  `agent/guarded_agent.py` lists "passengers, flights, cabin" as example arguments, although
  this study is retail-only. It is left unchanged because the v1 results were produced with it.
* **Not ablated:** `verify` alone, `verify` with a stronger reviewer model, and `retry` alone
  (it never triggered).

## Reproduce

Needs `uv`, git, a GPU with ~4 GB free, and a GGUF of qwen3.5:4b (any llama.cpp server on
`127.0.0.1:8089` works; `scripts/start_server.ps1` is the exact Windows launch line used; pass `-ModelPath <gguf>` or
set `TAUBENCH_MODEL_PATH`).

```bash
git clone https://github.com/sierra-research/tau2-bench
git -C tau2-bench checkout 768f3d8fe8528b4f32a5096f9ed008ae50f48ead
(cd tau2-bench && uv sync)
uv run --project tau2-bench python scripts/make_split.py 15 20   # writes splits/dev.txt, splits/test.txt

# dev
CONC=2 bash scripts/run_arm.sh llm_agent dev_baseline dev 2
GUARD_FIXES=prompt,verify CONC=2 bash scripts/run_arm.sh guarded_agent dev_guard_v1 dev 2
GUARD_FIXES=prompt,retry  CONC=2 bash scripts/run_arm.sh guarded_agent dev_guard_v2 dev 2
# held-out test, run once
CONC=2 bash scripts/run_arm.sh llm_agent test_baseline test 2
GUARD_FIXES=prompt,retry  CONC=2 bash scripts/run_arm.sh guarded_agent test_final test 2

# numbers
uv run --project tau2-bench python scripts/summarize.py tau2-bench/data/simulations/test_*/results.json
uv run --project tau2-bench python scripts/taxonomy.py  tau2-bench/data/simulations/test_*/results.json
```

`run_arm.sh` calls `agent/run.py`, which is the normal `tau2` CLI plus two things: it
registers `guarded_agent`, and it points tau2's NL-assertion judge at the local model
(`TAU2_JUDGE_MODEL`). Both arms use the same judge. Two practical notes:
`"extra_headers": {"Connection": "close"}` in the model args avoids a 10-minute hang
(llama-server drops idle keep-alive sockets and the client waited for the full read timeout),
and `max_tokens` stops the small model from rambling.

## Tests

`pytest` (no GPU, no tau2 install needed) checks the pass^k math and recomputes every pass^k
value in the results table, and the taxonomy counts, from the committed `results/*/results.json`.

## Layout

```
agent/      guarded_agent.py (the fixes), run.py (tau2 CLI wrapper)
scripts/    run_arm.sh, make_split.py, summarize.py, taxonomy.py, failures.py, runinfo.py, start_server.ps1
splits/     dev.txt, test.txt
tests/      pytest: pass^k math, README table and taxonomy recomputed from results/
results/    raw tau2 results.json per run + summary.json, taxonomy.jsonl, runinfo.txt
paper/      paper.tex / paper.pdf (short write-up)
WRITEUP.md  plain-language summary
```

## References

* S. Yao, N. Shinn, P. Razavi, K. Narasimhan. *τ-bench: A Benchmark for Tool-Agent-User
  Interaction in Real-World Domains.* arXiv:2406.12045, 2024 (ICLR 2025).
* V. Barres, H. Dong, S. Ray, X. Si, K. Narasimhan. *τ²-Bench: Evaluating Conversational
  Agents in a Dual-Control Environment.* arXiv:2506.07982, 2025 (ICML 2026, PMLR 306).

License: MIT (this repo). tau2-bench is not vendored; it keeps its own license.
