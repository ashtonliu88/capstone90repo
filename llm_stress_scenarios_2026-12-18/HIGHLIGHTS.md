# LLM generation · What to read first

The LLM designs shocks to demand. A fixed replenishment policy decides how much to order. The most useful result so far is a concrete failure pattern that we can replay. The experiments have yet to establish a consistent advantage over simpler generators.

**How to read the scores.** In the main S9 tests below, we move 5% of demand across weeks or stores while keeping each product's total fixed. A 1 percentage point (pp) drop in fill rate means one extra unit lost per 100 requested. Higher scores mean more severe tests. Compare methods within each experiment because the selection and scoring rules change.

## 1. What did the agent find?

[19 English](notebooks/en/19_Scenario_Gallery.ipynb) · [中文](notebooks/zh/19_Scenario_Gallery.ipynb) · [20 English](notebooks/en/20_Lull_Then_Surge.ipynb) · [中文](notebooks/zh/20_Lull_Then_Surge.ipynb)

Start with case A in 19. Moving half the demand for low-volatility products in weeks 8–15 four weeks later creates a lull. Orders fall, then delayed demand arrives before inventory recovers. This single GNN-150 case scored **5.05 pp in search and 4.91 pp on held-out products**. The other two examples show why we also check realism and feasibility.

Notebook 20 tests both directions of the shift. Delays hurt GNN-150 and DataDrivenNet more than advances. GNN-12 showed little directional response. Keep this pattern as a test case and check it on each policy.

## 2. Does an LLM improve search?

[26 English](notebooks/en/26_R4_E27_Generators.ipynb) · [中文](notebooks/zh/26_R4_E27_Generators.ipynb) · E27, split B

With the same repair and tuning procedure, we selected three distinct scenarios on search products and averaged their held-out scores. Astra scored **2.21 pp** across 5 batches, random proposals **2.03** across 10, and a deterministic rule **2.91** in its one batch. The Astra–random difference was +0.18 pp (95% bootstrap interval −0.95 to +1.26). The data leave both an advantage and a disadvantage plausible.

## 3. Does a high score mean the agent found different weaknesses?

[35 English](notebooks/en/35_R5_Codex_vs_Handwritten_Agent.ipynb) · [中文](notebooks/zh/35_R5_Codex_vs_Handwritten_Agent.ipynb) · E40, split C

Codex with Astra wrote Python, ran up to 40 simulations and submitted three scenarios per run. Across five BASE runs, the mean fell from **6.56 to 2.63 pp** when near-duplicates received zero credit. In a separate check, none of the 15 scenarios remained valid when we reduced the available headroom under store caps by 10%.

[39 English](notebooks/en/39_R9_What_Should_the_LLM_Do.ipynb) · [中文](notebooks/zh/39_R9_What_Should_the_LLM_Do.ipynb) · E44, split C

Here the model wrote mechanisms and a numerical search tuned them. Each run had 40 simulations. We scored the best delay, advance and store transfer, counting missing types as zero.

| Proposals | Runs | Three-type mean (pp) | Stricter classification (pp) |
|---|---:|---:|---:|
| Astra with diagnostic probes and tuning | 5 | 4.02 | 3.02 |
| Random patterns with tuning | 16 | 3.69 | 3.45 |

The ordering reversed under the exploratory stricter definitions. The methods also used different tuning step sizes. We cannot attribute the difference to the model alone.

## For the team's next comparison

Use the same policy, product split, movement budget, caps and simulation budget for each generator. Agree on the scenario categories before running the comparison. Report held-out loss alongside invalid submissions, repeated patterns and run-to-run variation. For the separate question of how closely generated shocks resemble historical sales, see [36 English](notebooks/en/36_R6_Real_Data_Check.ipynb) · [中文](notebooks/zh/36_R6_Real_Data_Check.ipynb).

These are selected results from saved runs. The [report](REPORT.md) gives the setup and limitations, and the [experiment log](EXPERIMENTS.csv) maps experiment IDs to notebooks.
