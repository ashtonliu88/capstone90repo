# LLM stress-scenario generation on the Alvo S9 network (2026-12-18 to 12-19)

**Can a large language model, or a system built around one, generate supply-chain stress scenarios that are realistic, diverse, executable and damaging, and how should such generators be compared fairly?** Four rounds of experiments (E01–E36) ran overnight from 2026-12-18 19:47 to 2026-12-19 04:45 PST. Claude Code ran them autonomously on the reproduced GNN inventory policy from Alvo et al.

All numbers come from real runs.

## Results in brief

- **As a proposal step in a fixed pipeline, no LLM beat random search.** Each model was compared at an equal simulation budget on the main target. A simple pre-registered rule scored highest.
- **A general coding agent did better.** The Codex CLI agent with the older gpt-5.6-luna scored 3.35 pp, against 1.59 for the same model in our pipeline. All 18 of its scenarios were valid.
- **The harness mattered more than the model.**
- **The strongest mechanisms the LLMs found could be turned into deterministic rules.**

See [REPORT.md](REPORT.md) for the setup, the metric, what each round did, the literature, overall conclusions and next steps.

## Contents

| File | Contents |
|---|---|
| [REPORT.md](REPORT.md) | Report on all four rounds, in English. Start here. |
| [EXPERIMENTS.csv](EXPERIMENTS.csv) | One row per experiment: question, methods, models, cost, key result, notebook |
| [notebooks/](notebooks/) | 32 executed notebooks with code, tables and figures, in Chinese |

| Notebooks | Round | Topics |
|---|---|---|
| 00 | All | Index and overview |
| 01–09 | 1 | Simulator audit and metrics, re-audit of earlier results, input ablation, feedback and diversity, output formats, model comparison, new operators, non-LLM and hybrid baselines (E01–E12) |
| 10–20 | 2 | Repeats and prompts, multi-agent, reverse stress testing, known optimum, supply operators, search spaces, guided diffusion, time holdout, closed loop, scenario gallery (E13–E22) |
| 21–23 | 3 | LLM-written search spaces, closed loop v3, holdout validity prediction (E23–E26) |
| 24–31 | 4 | Frozen protocol, fixed-budget generator comparison, prompt sensitivity, likelihood-weighted reverse stress, direction bias, general-agent controls, real Codex vs dedicated pipeline (E26 v2–E36) |

The notebooks were saved with their outputs, so they can be read on GitHub without running anything. Paths that appear in them, such as `results/…` and `src/…`, refer to the full local project folder.

## Not included

The following stay local: the experiment code (`src/`, `experiments/`), raw result JSON, the LLM response cache, the per-call API ledger, the retrained GNN weights and the working notes. Re-running the notebooks needs those files, and they can be added if the team wants to reproduce the runs. No API keys or credentials are in this folder.
