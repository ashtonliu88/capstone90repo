# LLM stress tests for inventory policies · December 18–23, 2026

## What changed in rounds 5–9?

We tested where an LLM helps design stress scenarios for a fixed policy. A coding agent found severe shortages, but many of its proposals were similar. We have yet to find an approach that consistently beats numerical search across scoring rules and policies.

The following results are exploratory. We checked selected tables against saved runs. Several tests branched off from the original question, and the full set has not been independently reproduced. The five-store pilot connects this work to the team baseline. Sections B–D cover the main follow-ups. Notebooks 33–39 also cover metric sensitivity, demand data, and historical events.

### A. Can the LLM recover the vulnerable window in the five-store pilot?

We used the team's one-warehouse, five-store setup. Store 0 sees a demand surge in periods 48 and 49. Two consecutive replenishment requests disappear. The model chose when that outage should start from 13 possible offsets, given the rules and objective. We fixed both shocks in advance.

| Selection method | Offsets proposed | Selected on search paths | Interaction penalty on evaluation paths |
|---|---|---:|---:|
| Astra, one batch | +1, 0, −1 | +1 | 30.51 |
| Astra, feedback after each choice | +1, 0, −2 | +1 | 30.51 |
| Exhaustive sweep | −6 through +6 | +1 | 30.51 |
| Simultaneous onset | 0 | 0 | 30.43 |
| Random three, best on search paths | All 286 triples averaged | Varies | 21.85 |

An offset of +1 drops requests in periods 49 and 50, just after stores observe the first spike. The interaction penalty measures the extra shortage penalty from combining the two shocks beyond their separate effects on matched paths. The two Astra variants shared their first pick. This small pilot identifies a vulnerable window. The tiny gap to simultaneous onset gives little reason to prefer one exact offset. Timing scores come from our local replay, which differs slightly from the team's original table.

### B. What can a coding agent discover on its own? · E40

In Alvo S9, three warehouses serve 21 stores. We fixed a locally trained 150-epoch GNN replenishment policy. On split C, the generator could search on 144 products and submit three programs for evaluation on the other 144. The product split applies to scenario search. The policy trained on earlier weeks of all products.

Each test moves 5% of total demand across stores or weeks, preserving each product's total over 21 weeks and respecting historical caps. The agent could write Python, call the simulator up to 40 times and revise its approach. The simulator measured additional lost sales as a percentage of total demand. A score of 4 percentage points (pp) means four more lost units per 100 requested. Higher scores mean more damaging tests.

| Codex configuration | Runs | Mean of three slots, pp | After discounting similar tests, pp | Valid with tighter caps |
|---|---:|---:|---:|---:|
| Astra, BASE | 5 | 6.56 | 2.63 | 0/15 |
| Astra, COMBO | 5 | 6.48 | 2.17 | 0/15 |
| Luna, BASE | 6 | 1.96 | 1.64 | 18/18 |
| Luna, COMBO | 6 | 2.41 | 1.46 | 15/18 |

BASE supplied data, history, network information and source code. COMBO supplied baseline behavior, a construction tool and data in the prompt, omitting the source. The two model settings were gpt-6.3-astra at medium effort and gpt-6-luna at high effort. Token costs differed.

Run scores use zero for an empty or invalid slot. For the diversity check, keep the higher-scoring submission when the absolute correlation between two store-by-week change maps on search products reaches 0.9. The other slot earns zero and the denominator stays three. The separate cap check shrinks allowable headroom by 10%. Both diagnostics use saved evaluations. They show how strongly the result depends on the constraints.

### C. What if the LLM writes the test logic and an algorithm tunes it? · E44

One actual Python proposal assigns high removal weights to the first few weeks and high addition weights near a later peak. The hypothesis was that a lull might suppress orders just before demand rebounds. The function returns weights. A separate allocator enforces the movement and cap constraints.

In run MECH-AP_C_00, Astra proposed eight families. After 20 simulations it received results including the weeks and stores with extra losses, then proposed four more. A numerical search tuned the parameters. The first family above reached 4.62 pp on search products and 4.54 pp on held-out products. The model's explanation is a hypothesis about the policy.

Here we scored coverage explicitly. We took the best held-out score for each of three types of shift (later, earlier, across stores) and averaged them, with zero for missing types. This changes the objective from E40.

| Proposal source | Runs | Three-type mean, pp | Stricter regrade, pp |
|---|---:|---:|---:|
| Random patterns + tuner (TUNE) | 16 | 3.69 | 3.45 |
| Astra + probes + tuner (MECH-AP) | 5 | 4.02 | 3.02 |
| Luna + probes + tuner (MECH-LP) | 16 | 2.97 | 2.78 |
| Four Luna specialists (MECH-LPX) | 16 | 3.31 | 3.09 |
| Four independent Luna calls (MECH-LPR) | 16 | 3.46 | 3.28 |

All five rows used 40 simulations per run, including four diagnostic probes where applicable. The Astra lead was small and reversed under the exploratory stricter regrade. That check requires at least half the movement across weeks and a mean shift of at least one week for a timing label, or at least 75% within the same week for a store label.

The 120 scored E44 runs include further controls. MECH-L omits probes, A2L passes Astra ideas to Luna, SOLO uses an independent coding loop, and HYB calls a model after initial numerical search. Only one SOLO-A run was available. It scored 6.10 and fell to 2.20 on regrading. Four runs stopped by the spending guard were excluded. One blocked SOLO-L run scored zero. The HYB and TUNE logs agree on the first 12 proposals, then use different perturbation scales (0.25 and 0.20). Their difference cannot isolate the effect of adding the LLM.

### D. Which findings carry over? · Exploratory checks

- **Reuse (E46).** Two libraries of Astra proposals scored 4.33 and 4.58 on Iowa demand with a retrained GNN. Three similarly selected random libraries scored 2.96–3.30. With DataDrivenNet on the original data, Astra scored 2.04–2.50 and the random libraries scored 2.69–3.23. Each library used five source runs and two tuning seeds per target. These small samples suggest testing transfer across policies before choosing a generator.
- **Allocation (E48).** We compared filling the highest-priority cells first with spreading demand proportionally, using the same saved families and retuning under the stricter labels. Priority filling improved the average of the two timing scores in 26/26 pairs (+0.98 pp on average). Including store shifts reduced the gain to 15/26 pairs (+0.18 pp on average). Concentrating demand can sacrifice coverage.

E46 uses SETA, SETL and SETR for Astra, Luna and random libraries. TUNE searches from scratch. Targets are Iowa with an adapted GNN, Iowa with a GNN trained from scratch (iowascratch), DataDrivenNet (ddn) and a 12-epoch GNN (g12). E48 suffixes G and P identify priority and proportional filling. RF-G is an unpaired random-feature control. The E44 strict column regrades existing submissions. E48 retunes under the new rule.

A useful next comparison would fix the allocator, give both generators the same search budget and require different, plausible scenarios. These tests measure simulated vulnerability. They do not estimate how often a real disruption occurs or whether a policy repair works.


---

# LLM-based supply-chain stress-scenario generation: report on four rounds (2026-12-18 to 12-19)

**Question.** Can a large language model, or a system built around one, generate stress scenarios that are realistic, diverse, executable and damaging for a learned inventory policy? How should such generators be compared fairly with conventional search?

**Short answer.**
- Used as a proposal step inside a fixed pipeline, the LLMs we tested added nothing measurable over random search or a simple pre-registered rule.
- Given the same simulator, budget and grader, a general coding agent (Codex CLI) did better than every fixed pipeline for two of the three models: gpt-5.6-luna (3.35 against 1.59) and gpt-6.3-astra (6.58 against 2.21).
- The agent did not clearly help the main model, gpt-6-luna (2.45 against 2.02). How much an agent adds depends on the model.

Claude Code designed and ran the experiments autonomously over about nine hours, in four rounds. Every number below comes from a real run. A follow-up run the same evening (E36b) filled in the Codex results for the other two models. Experiment IDs (E01–E36b) refer to [EXPERIMENTS.csv](EXPERIMENTS.csv). The [English notebooks](notebooks/en/) and [Chinese originals](notebooks/zh/) hold the code, tables and figures.

## 1. Setup

**System under test.**
- **Environment.** The S9 setting of Alvo et al. ([2306.11246](https://arxiv.org/abs/2306.11246)): 3 warehouses, 21 stores, 55 supply edges, lost sales, and real weekly Favorita demand for 288 products.
- **Policies.** We used the authors' simulator and GNN replenishment policy. The locally trained 12-epoch GNN is weak, at 68.7% holdout fill rate. We therefore also trained the same architecture for 150 epochs (GNN-150, 92.8% fill), and used it as the main target.
- **Reproduction check.** GNN-150's train / dev / test profit is 612.15 / 590.16 / 540.40, against 622.05 / 590.60 / 537.06 in the paper's Table 22 (−1.6%, −0.1%, +0.6%). The paper's "profit relative to just-in-time" figure did not reproduce: our just-in-time profit is about 6% lower. We therefore report absolute profit only.
- **Secondary targets.** GNN-12 and the authors' DataDrivenNet (DDN).

**Scenario.**
- The main task redistributes each product's demand across stores and weeks at a fixed L1 intensity τ. Most experiments use τ = 10% of total demand.
- Total demand per product is conserved, and each store-week cell has a cap derived from history.
- Fixing the intensity matters. Without it, "more demand" alone produces damage (see round 1).
- Rounds 1–2 also tested supply-side operators: outages, lead-time changes, transit delays and record errors.

**Metric.** This is our own stress-test metric, not one from the paper. The primary score is the extra lost sales a scenario causes, as percentage points (pp) of total demand, on holdout products:

$$
\text{pp} = 100 \times \frac{\text{lost sales}_\text{scenario} - \text{lost sales}_\text{baseline}}{\text{total demand}}
$$

- A scenario that violates conservation or the caps scores 0.
- A generator's score is the mean of its top three distinct scenarios.
- We also report validity, cost, diversity, transfer to other policies and periods, and, in round 4, plausibility (Mahalanobis distance to historical demand changes).

**Where the metric comes from.** Scenarios only redistribute demand, so total demand is the same with and without the scenario. pp is therefore the drop in unit fill rate, the β service level standard in inventory work:

$$
\text{pp} = 100 \times (\text{fill}_\text{baseline} - \text{fill}_\text{scenario}), \qquad \text{fill} = 1 - \frac{\text{lost sales}}{\text{total demand}}
$$

- **Paired replay.** Each score compares two runs with the same policy, products and deterministic simulator, with and without the scenario. This removes the policy's own baseline shortfall.
- **Origin.** We adapted the fill-rate loss used in an earlier stress-test pilot in this project. That pilot added demand, which lowers fill rate under any finite-inventory policy no matter where the extra demand goes. We therefore fixed the intensity and used conservation-preserving redistribution, so the score reflects where and when demand moves, not how much.
- **Why not profit.** Alvo et al. evaluate policies by profit. Profit rises when demand is added, because extra demand brings extra revenue, so it does not work as a stress score.
- **Relation to the literature.** The idea is close to failure severity in adaptive stress testing and to loss as a percentage of baseline volume in reverse stress testing ([2511.07289](https://arxiv.org/abs/2511.07289)). Neither defines this formula.
- **Limitations.** pp weights every lost unit equally, regardless of price, and ignores holding costs. Lost revenue and profit are reported as secondary metrics.

**Splits.**
- Generators only see "search" products. Results are reported on "holdout" products.
- Rounds 1–3 used split A (144/144).
- Round 4 used split B: the same 288 products re-split with a new seed, under a protocol frozen before any split-B result existed. Split B's holdout is new only to the generators, since the policies were trained on all products.

**Models and cost.**
- Models: gpt-6-luna (cheap; the main model in round 4), gpt-6.3-astra (strong; used as a capability-boundary control) and gpt-5.6-luna. Round 1 also used gpt-6.2-sol.
- API spend: $11.00 over 873 paid calls.
- The Codex runs used a ChatGPT login, not the API budget. At API prices one run costs about $0.03 with gpt-5.6-luna, $0.006 with gpt-6-luna and $0.78 with Astra.

## 2. What each round did

### Round 1 (E01–E12): build the harness and audit the first results

- **E01–E02 (re-audit).** An earlier result ("8/8 Astra scenarios hit, −7.3 pp fill") was almost entirely intensity: random demand increases of the same size gave about 7.4 pp. Profit even rose, because added demand adds revenue. From here on, intensity is fixed and demand is redistributed, not added.
- **E03 (information ablation).** The model needs per-store failure trajectories to propose anything useful. With a black-box description only, Astra scored about 0 at τ = 3%.
- **E05 (validator feedback).** Returning the validator's rejection reasons raised validity from 0–3/8 to 6–8/8 across models.
- **E06–E07 (feedback type).** An OPRO-style score history raised the peak (3.62 pp) but collapsed onto a single failure mode. A coverage archive spread over 13 cells, with a lower peak.
- **E09 (output format).** Code output reached the best single scenario (4.05) but ran only 3/8 times.
- **E10 (new operators).** Models read the code and proposed sensible new operators. Without an intensity budget, however, they push intensity to the maximum.
- **E11–E12 (non-LLM baselines).** We added random search, trajectory rules, CEM, white-box projected gradient ascent (PGA) through the differentiable simulator, and hybrids. On GNN-150, PGA was the strongest single method: 4.18 pp on search, 3.75 on holdout. CEM reached 2.19 on holdout.
- **Policy dependence.** On the weak GNN-12 the problem is almost linear: a first-order gradient prediction correlates with damage at r = 0.97–0.99. Scenarios did not transfer between policies: the rank correlation of damage was −0.51.

### Round 2 (E13–E22): repeats, controls and new methods

- **E13 (repeats).** Astra averaged 2.08 [1.47, 2.65] pp over five repeats, inside the band of random draws. The best of 8 LLM scenarios was below the best of 8 random scenarios, because LLM scenarios resemble each other while random search has a long tail. Prompt variants such as "mechanism first", "be diverse" and few-shot all did worse than the plain prompt.
- **E14 (multi-agent).** At equal compute, multi-agent roles gave no significant gain. They mainly helped feasibility.
- **E15 (reverse stress testing).** Reaching 1 pp of damage takes τ = 3.1% on GNN-150 and 4.3% on GNN-12. Damage grows monotonically with intensity, with no threshold.
- **E16 (known optimum).** On a small setting with a known optimum, LLMs and simple rules were both near-optimal. The setting was too easy to separate them.
- **E17 (supply operators).** Supply-side weakness profiles are policy-specific and even reversed between GNN-12 and GNN-150.
- **E18 (search spaces).** The search space mattered more than the optimiser. Low-dimensional mechanism templates reached 3–4 pp in 60 simulations. CMA-ES over a 147-dimensional field reached 1.1–1.9 in 240.
- **E19 (guided diffusion).** A small simulator-guided diffusion model raised damage from 0.94 to 2.13 pp while staying more plausible than PGA.
- **E20 (time holdout).** Damage rankings transfer across time periods (Spearman 0.80–0.995), but cap feasibility often does not: only 17–44% of optimised scenarios stayed valid.
- **E21–E22 (closed loop).** A closed LLM loop found the project's strongest scenario at the time: 5.05 pp (holdout 4.91), a "lull then surge" that delays mid-period demand. Its variance across runs was large. E22 confirmed that lull-then-surge hurts both learned policies that adapt to recent demand.

### Round 3 (E23–E26): LLM-designed search spaces

- **E23 (LLM-written templates).** Templates the LLM wrote itself were weaker than researcher-written ones: Astra's best were 1.1–2.4 pp against 3.1–3.5.
- **E24 (closed loop v3).** Running the closed loop several times in parallel raised the expected best result from 2.73 to 3.83. DDN's main weakness turned out to be spatial (its weakest store), not timing.
- **E25 (prompt styles).** All three tested prompt styles significantly hurt Astra.
- **E26 (predicting holdout validity).** The cap-use ratio and tail extrapolation predict whether a scenario stays valid on new products, with AUC about 0.77. Split-half and dev-period checks do not predict it.

### Round 4 (E26 v2–E36): frozen protocol, fixed-budget comparison, general agents

- **Protocol.** We wrote down the evaluation protocol, primary contrasts and predictions before computing any split-B result. Every later change is logged as a deviation.
- **E29 (alignment).** Matched the reproduction to the paper, as described in §1.
- **E30 (review).** Checked three observations from an independent reviewer.
- **E27 (main comparison).** Generators were compared at a fixed simulation budget (40) through the same pipeline: proposals, deterministic cap repair, hill-climb and an optional feedback round.
- **E28 (prompts).** Tested wording, input information, feedback, reasoning effort and LLM-as-judge.
- **E31 (likelihood-weighted reverse stress).** A new method based on [2511.07289](https://arxiv.org/abs/2511.07289): find the historically most plausible scenario that reaches a target loss.
- **E32–E33 (known optimum and direction bias).** Exhaustive search of a small known-optimum family, plus a direction-bias diagnosis.
- **General-agent controls.** E34 is a hand-written agent loop. E36 is the real Codex CLI. E35 turns an agent's mechanism into a rule. E34c measures transfer and diversity.

Main comparison (GNN-150, τ = 10%, split B holdout, invalid = 0; mean [95% CI]):

| Model | Dedicated pipeline (E27) | Hand-written agent (E34) | Codex CLI agent (E36, E36b) |
|---|---|---|---|
| gpt-6-luna | 2.02 [1.57, 2.45], 8 batches | 1.74 [1.02, 2.15], 6 runs | 2.45 [1.84, 3.53], 6 runs, reasoning on (0.64 with reasoning off) |
| gpt-5.6-luna | 1.59 [1.16, 2.03], 8 batches | 1.02 (0 and 2.03), 2 runs | **3.35 [2.74, 3.90], 6 runs** (3.48 in 3 runs on the newer CLI) |
| gpt-6.3-astra | 2.21 [1.44, 2.99], 5 batches | 6.63, 1 run | **6.58 (6.52, 6.69, 6.53), 3 runs** |
| No LLM | random 2.03; pre-registered rule 2.91; exhaustive shift family 3.37 (larger budget; 2.11 at equal budget) | — | — |

**E36b (follow-up).** The first Codex runs used CLI 0.145.0, which refused gpt-6-luna and gpt-6.3-astra (`model_not_in_accessible_catalog`). With CLI 0.179.0, the same ChatGPT login accepted all three models.
- **Version.** The newer CLI by itself did not change results: gpt-5.6-luna scored 3.48 against 3.35, +0.13 [−0.83, 1.20].
- **Reasoning effort.** In Codex 0.179.0, gpt-6-luna at "medium" effort produced no reasoning tokens. Through the API the same setting used about 3,000 per call. Without reasoning it scored 0.64, below random. With "high" effort (reasoning on) it scored 2.45, and all 18 scenarios were valid. That is not significantly different from the pipeline (+0.43 [−0.44, 1.61]) or from random.
- **Astra.** Astra in Codex reproduced the hand-written agent's result and beat Astra in the pipeline by +4.37 [3.59, 5.17] pp. All three runs converged on the same sparse "cut, then fill to the cap" shape, which is invalid under split A's cap table. Each run returned three near-identical scenarios.
- **Isolation gap.** Temporary folders shared across episodes were readable, so an agent could have seen another episode's files. An audit of all 20 Codex runs found no such access.

Other round-4 results:
- **E27, holdout validity and cost.** Codex delivered 18/18 valid scenarios; the luna pipeline's holdout validity was 0.67. A Codex run took about 4 minutes and used on average 35 of its 40 simulations. In the hand-written loop the same model used about 1.5. Codex scenarios also transferred best to DDN (1.89) and GNN-12 (0.64).
- **E27, where the LLM helps.** Astra beat random clearly only where random search is weak: on DDN, +1.33 [0.25, 2.51] pp. At τ = 3%, nothing separated the methods. Applying the cap margin during search, rather than as a post-filter, added 0.66 [0.34, 0.98] pp.
- **E28 (prompts).** Wording effects were lost in sampling noise. Score feedback did not help. Per-week failure trajectories were the only input worth keeping. An LLM judge of mechanism direction matched a one-line rule.
- **E32–E33 (direction bias).** The best single shift postpones mid-period demand by 3–4 weeks, yet Astra never proposed a postponement in 80 proposals. A neutral direction-coverage constraint raised it from 2.21 to about 3.05 (diagnostic only).
- **E34–E35 (Astra's mechanism).** Astra in the hand-written agent found a per-product "cut supply, then hit the product's own late peak at the cap" mechanism. Written as a deterministic rule (ZEROPEAK), it reproduced 6.2–6.3 pp, and stayed valid with a 0.8 cap margin. It sits at the edge of what the grader allows: very sparse, with cells near their caps.
- **E31 (plausibility).** Reaching +2 pp traces a severity-plausibility frontier. PGA needs the least intensity but is the least plausible. The likelihood-weighted method is the most plausible but needs τ ≈ 9.3%. Astra sits in between.

## 3. Literature we drew on

| Paper | What we took from it | Where |
|---|---|---|
| Alvo et al., [2306.11246](https://arxiv.org/abs/2306.11246) | System under test; differentiable simulator reused for white-box gradient attacks | All; E04, E12, E29 |
| Adaptive Stress Testing, [1811.02188](https://arxiv.org/abs/1811.02188), [1908.01046](https://arxiv.org/abs/1908.01046) | Report failure, severity and likelihood separately; compare against a reference policy | E01, E31 |
| Reverse stress testing for supply chains, [2511.07289](https://arxiv.org/abs/2511.07289) | Most-likely scenario for a target loss, via historical covariance | E15, E31 |
| LLMTester [2412.06684](https://arxiv.org/abs/2412.06684), Teach-to-Crash [2609.27296](https://arxiv.org/abs/2609.27296), ChatScene [2405.14062](https://arxiv.org/abs/2405.14062) | LLM proposes structure, numeric search tunes parameters; history feedback; validators | E05, E06, E11, E18 |
| PlannerForge, [2609.08965](https://arxiv.org/abs/2609.08965) | Strict schemas and deterministic tools around the LLM | DSL and validator |
| OPRO [2309.03409](https://arxiv.org/abs/2309.03409), ProTeGi [2305.03495](https://arxiv.org/abs/2305.03495) | Score-history feedback, and its overfitting risk | E06, E28 |
| MAP-Elites [1504.04909](https://arxiv.org/abs/1504.04909), DiCriTest [2508.11514](https://arxiv.org/abs/2508.11514) | Diversity archives and coverage | E07 |
| LD-Scene [2505.11247](https://arxiv.org/abs/2505.11247), AdvDiffuser [2410.08453](https://arxiv.org/abs/2410.08453) | Guided diffusion for severe but plausible scenarios | E19 |
| Scaling agent systems, [2512.08296](https://arxiv.org/abs/2512.08296) | Get single-agent tool use right before adding agents; match compute | E14 |
| LLM counterfactual financial stress scenarios, [2512.07867](https://arxiv.org/abs/2512.07867) | Cheap model plus strict plausibility gates | Round 1 model choice |
| PromptEval [2405.17202](https://arxiv.org/abs/2405.17202), paired evaluation [2110.10746](https://arxiv.org/abs/2110.10746), [2608.22659](https://arxiv.org/abs/2608.22659), MT-Bench [2306.05685](https://arxiv.org/abs/2306.05685), [2406.07791](https://arxiv.org/abs/2406.07791) | Report prompt distributions, not single prompts; cluster bootstrap and Holm correction; judge position bias | Round-4 protocol, E28 |
| LLM ordering agents under typhoon warnings, [2611.39259](https://arxiv.org/abs/2611.39259) | The reverse setting, with an LLM as the policy; a candidate future target | Not yet used |

An arXiv search for supply chain + LLM + stress scenario generation found nothing directly comparable. This is based on search pages, not a systematic review.

## 4. Overall conclusions

1. **As a proposal step in a fixed pipeline, the LLM has no independent value here.**
   - At equal simulation budget, with the same repair and optimisation, neither Astra nor luna beat random search on the main target. A simple pre-registered rule scored highest (2.91), though none of the pre-specified contrasts was significant.
   - The LLM's advantage appears only where random search is weak (DDN, GNN-12). Even then, the evidence covers four settings and few batches.
   - Earlier signs of an LLM advantage came from comparisons that were not budget-matched: per-proposal scores and single random seeds.
2. **A general agent amplifies models that iterate with the simulator, by an amount that depends on the model.**
   - Moving from the pipeline to Codex added +4.4 pp for Astra and +1.8 for gpt-5.6-luna, but only +0.4 (not significant) for gpt-6-luna.
   - Inside the same agent, models still differ widely: 6.58, 3.4 and 2.45. Both the harness and the model matter.
   - The visible difference is behaviour. Strong runs wrote probes and checks and used most of the simulation budget. Weak runs barely called the simulator.
   - The configuration has to be checked. One setting silently switched reasoning off and cut gpt-6-luna's score to a quarter.
   - We have not isolated which harness feature causes the gain. Token budgets and action spaces were not matched.
3. **LLMs are most useful for discovering mechanisms, not for producing every scenario.**
   - The strongest results (lull-then-surge, the postponement shift, ZEROPEAK) became deterministic rules that run at no cost and reproduce exactly.
   - A sensible division of labour: an agent explores and proposes a mechanism; code then executes it at scale.
4. **What a dedicated system should still provide is guardrails.** Agents did not add these on their own:
   - cap margins and checks against other cap tables and products;
   - diversity: Codex twice returned three identical scenarios on DDN;
   - sparsity and plausibility limits;
   - sandboxing: Codex's default sandboxes could read the API key file.
5. **The grader defines what counts as reasonable.**
   - With only intensity and caps constrained, the strongest scenarios drift toward sparse, at-the-cap shapes.
   - Damage should be reported next to plausibility, cap use and transfer.
   - Scenarios are policy-specific. Damage rankings transfer across time better than feasibility does.

**Earlier results that later rounds corrected.**
- The first headline numbers measured intensity, not insight.
- The weak 12-epoch policy made the problem nearly linear, so easy rules looked as good as LLMs.
- Round 3's "Astra beats random" did not survive a budget-matched, pre-registered test.
- The apparent brittleness of researcher templates was aggressiveness, not overfitting.
- Every round-1 to round-3 comparison ran inside one restricted scenario language (DSL). Unrestricted agents found stronger mechanisms outside it.

## 5. Limitations and next steps

**Limitations.**
- One network and one main task family (demand redistribution); three policies; one 21-week test window.
- The general-agent results are exploratory, added after the main comparison: 6 Codex runs, 1 Astra agent run.
- Split B's holdout overlaps split A's search products.
- Plausibility is measured only statistically, not by domain experts.

**Next steps.**
1. **Strengthen the agent runs.**
   - Give each episode its own temporary folder.
   - Check reasoning tokens before every run.
   - Compare gpt-6-luna across reasoning levels.
   - Re-run Astra with cross-table validity and diversity checks, to see how much of its 6.6 pp depends on the cap edge.
   - Add more repeats with matched token budgets.
2. Move the guardrails (cap margin, cross-table validity, diversity) into the `check` tool the agent can call. Then test whether agents keep their damage without the edge-case shapes.
3. Add per-product operators such as ZEROPEAK to the scenario language and repeat the fixed-budget comparison.
4. Make plausibility part of the grader, and compare methods on the severity-plausibility frontier.
5. Test supply-side operators, other policies and other networks.
