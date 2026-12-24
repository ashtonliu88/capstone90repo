# LLM stress-scenario generation on Alvo S9 · December 18–23, 2026

Can an LLM find weaknesses in a fixed replenishment policy by designing stress tests? We tried direct proposals, feedback, coding agents, multi-agent roles and numerical search over model-written scenarios.

**Start with the [English report](REPORT.md)** for the five-store pilot and selected S9 results. The [experiment log](EXPERIMENTS.csv) maps each experiment to a notebook. Some follow-ups explored adjacent questions. Treat results as preliminary, especially single runs and comparisons across different scoring rules.

## Notebook guide

| Notebook | Focus |
|---|---|
| [00](notebooks/00_Project_Overview.ipynb) | Overview and index |
| 01–09 | Round 1 · Simulator audit and metrics, re-audit of earlier results, input ablation, feedback and diversity, output formats, model comparison, new operators, non-LLM and hybrid baselines (E01–E12) |
| 10–20 | Round 2 · Repeats and prompts, multi-agent, reverse stress testing, known optimum, supply operators, search spaces, guided diffusion, time holdout, closed loop, scenario gallery (E13–E22) |
| 21–23 | Round 3 · LLM-written search spaces, closed loop v3, holdout validity prediction (E23–E26) |
| 24–31 | Round 4 · Frozen protocol, fixed-budget generator comparison, prompt sensitivity, likelihood-weighted reverse stress, direction bias, general-agent controls, real Codex vs dedicated pipeline (E26 v2–E36) |
| [32](notebooks/32_R4b_Codex_GPT6_Rerun.ipynb) | Codex follow-up on split B |
| [33](notebooks/33_R5_What_Improves_the_Agent.ipynb) | Agent tools, prompts and input data |
| [34](notebooks/34_R5_Metrics_Statistics_and_Blocks.ipynb) | Scoring metrics, statistics and request failures |
| [35](notebooks/35_R5_Codex_vs_Handwritten_Agent.ipynb) | Coding agents on split C and scenario diversity |
| [36](notebooks/36_R6_Real_Data_Check.ipynb) | Historical demand and realism checks |
| [37](notebooks/37_R7_Other_Datasets.ipynb) | Transfer to other demand datasets |
| [38](notebooks/38_R8_Blind_Test.ipynb) | Pre-shock product ranking for two historical events |
| [39](notebooks/39_R9_What_Should_the_LLM_Do.ipynb) | Mechanism generation, search, reuse and scoring sensitivity |

The 40 notebooks are in Chinese, with saved code, tables and figures. You can read them on GitHub. The latest round includes a clarification about the E48 scoring subsets and E44 tuning schedules. Paths to scripts, result files, model weights and API logs refer to the research workspace. Those dependencies are outside this folder, so a full rerun requires additional files.
