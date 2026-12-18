# Finding supply-chain disruptions that expose coordination failures

[Original question](spec.md) · [Reproduce the pilot](../experiments/README.md) · [Code and data to study](repository_guide.md)

**Recommendation.** Keep the cloned inventory simulator. Use it to test how a warehouse responds when requests disappear just as demand rises. Start with a search that enumerates feasible timings. When the number of possible schedules becomes large, compare a conditional Wasserstein GAN against guided diffusion over discrete events. Give both methods the same shock limits and simulator budget.

**Research question.** Given the same demand increase and communication downtime, can policy-guided generation find sequences that cause unusually high *additional* shortages through coordination failure? Can a policy adapted using those sequences reduce held-out tail costs without degrading ordinary service?

The strongest contribution would be evidence that a specific coordination rule breaks, a reproducible explanation of when it breaks, and a fix that survives a new search. The current pilot establishes feasibility with scripted rules. Realistic disaster probabilities, trained generators and LLM behavior remain open questions.

## 1. What the clone can establish

[Neural_inventory_control](https://github.com/MatiasAlvo/Neural_inventory_control/tree/7be6b49f92025b245c080136b2dbbd470036ed94) provides batched inventory dynamics, supply pipelines, lost sales, holding costs and differentiable policy training. Its one-warehouse policy observes all inventories and allocates centrally. The pilot adds local requests and message loss outside the clone. A later LLM policy can replace one decision function at a time while the same environment enforces physical constraints.

The saved single-store network cost **6.81 per period** against **7.26** for a base-stock target selected on independent paths, a 6.3% reduction. Both served about 93.9% of units. The network's lower cost largely reflects less holding cost. Selecting it solely for better shortage protection would be unjustified. A separate, scaled three-epoch warehouse run verified that training works. It did not establish convergence. See [the run log](../experiments/results/smoke.txt) and [paired results](../experiments/results/pilot.json).

### A failure you can replay

A store sees five extra units of demand in each of periods 48 and 49. The warehouse loses two consecutive requests from that store. It either ships nothing for a missing request or substitutes the store's ordinary mean demand, constrained by available stock. All other stores operate normally. The search changes only when the two requests disappear.

For each background path, let `S` be the network's shortage penalty summed over the 50 scored periods. Let `D` denote the demand shock and `M` the missing requests. Score

```text
I(policy, schedule) = S(D + M) − S(D only) − S(M only) + S(neither)
```

Positive values measure how much more costly the combination is than the two individual effects added together. This removes much of the incentive to select a store simply because demand there is expensive. Inventory nonlinearities can also produce interaction, so the changed-policy replay is essential.

The search tested 13 offsets on 256 discovery paths and chose **+1 period**. It then froze that timing before evaluating 1,024 new paths. Every row below uses the same path bank within its network. The uniform comparison averages the 13 possible timings on each path.

| Network and missing-request rule | Neither | Surge alone | Missing alone | Both | Interaction | Uniform timing interaction |
|---|---:|---:|---:|---:|---:|---:|
| Five stores, skip shipment | 201.69 | 269.36 | 236.15 | 334.35 | **30.53** | 8.56 |
| Five stores, use mean | 201.69 | 269.36 | 202.29 | 276.43 | **6.47** | 0.25 |
| Three stores, skip shipment | 122.94 | 178.77 | 158.56 | 245.72 | **31.33** | 10.00 |
| Three stores, use mean | 122.94 | 178.77 | 123.32 | 184.72 | **5.57** | 0.01 |

Values are mean shortage cost units per network path. Compare rules within networks. [Full sweep](../experiments/results/timing.csv) · [Trace](../experiments/results/trace.csv)

![Timing sensitivity and delayed stockout](../experiments/results/timing.png)

**What happened.** Orders placed today reach the target store two periods later. The initial surge draws down stock. Losing the requests in periods 49 and 50 leaves a replenishment gap in 51 and 52, even though demand has returned to normal. In period 52 an average of 3.58 units go unserved under the skip rule, versus 0.37 under the fallback. The second shortage is the clearest demonstration of a coordination failure.

**How strong is the evidence?** On the five-store network, the selected timing added 21.96 interaction units over uniform timing, with an approximate paired 95% interval of [21.12, 22.81]. The fallback reduced total shortage penalties under the combined shock by 57.91 units [56.75, 59.07], or **17.3%**, and reduced holding-plus-shortage cost by 71.30. Clean performance is identical by construction because the fallback runs only on missing messages. Test offsets −2 through +1 scored similarly. The highest held-out means occurred at −2 in the original network and −3 in the transfer network. The evidence supports a vulnerable window, with uncertainty about the precise peak.

The transfer test changed the store count, target store, delay from two to three periods and random paths. It preserved the network family and demand model. This is limited transfer within a synthetic model. The shock magnitudes were chosen for diagnosis. The pilot cannot estimate incident frequency or prove a learned search is more efficient than random search.

## 2. What to take from the five papers in capstonematerial

| Paper and evidence | Design implication and boundary |
|---|---|
| [Khakifirooz & Fathi, 2026](https://doi.org/10.1080/00207543.2026.2658137), sections 3 and 6 and Tables 4–5. The conditional GAN uses structural and operating features with a Wasserstein critic and gradient penalty. A separate inoperability model propagates shocks. Training uses 15,000 simulated scenarios for a 127-node automotive network. | Condition on topology, lead times, capacities and inventory. The **60.5%** in the spec compares mean simulated cascading failure impact **0.38 → 0.61 within the top 10%**. That quantity differs from shortage cost, agent-specific weakness and realized business loss. Avoid using it as a performance target. |
| [Alvo, Russo, Kanoria & Lee, arXiv v3](https://www.alphaxiv.org/abs/2306.11246?utm_source=alphaxiv-mcp&utm_medium=mcp), HDPO and settings S2/S7. Hindsight differentiable policy optimization uses pathwise gradients through simulated inventory decisions. | Reuse the physics and common demand paths. Train continuous neural controls efficiently. Rounded decisions, message deletion and external LLM calls break the assumptions needed for direct gradients. |
| [Xie et al., 2024, AdvDiffuser](https://www.alphaxiv.org/abs/2410.08453?utm_source=alphaxiv-mcp&utm_medium=mcp), equations 8–9 and Tables I–II. A learned reward signal steers latent denoising toward adverse driving interactions. | Separate the ordinary disruption model from a policy-specific failure predictor. The driving results motivate testing guidance. They provide no supply-chain performance estimate. |
| [Cont et al., Tail-GAN, v4](https://www.alphaxiv.org/abs/2203.01664?utm_source=alphaxiv-mcp&utm_medium=mcp), sections 3–5. The generator is evaluated through losses from multiple financial strategies, exploiting joint scoring of value at risk and expected shortfall. | Pass each generated path through several inventory policies. Check quantiles and mean tail loss on an independent reference set. Matching the tail distribution and deliberately searching for failures are distinct objectives. |
| [Chen, Wang, Kirschen & Zhang, 2018](https://www.alphaxiv.org/abs/1707.09676?utm_source=alphaxiv-mcp&utm_medium=mcp), conditional generation and temporal/spatial validation. Event labels steer renewable trajectories. | Condition on incident type and season. Test duration, recovery shape, lag correlation and cross-store co-occurrence. Plausible individual time points can still form implausible sequences. |

### Where the research gap is narrower than it first appears

[Smith et al.](https://arxiv.org/abs/2511.07289) already work backward from supply-chain failure thresholds. [Wang et al.](https://arxiv.org/abs/2609.17373) couple GAN-generated, correlated weather disruptions to freight optimization. [Lee et al.](https://arxiv.org/abs/1811.02188) search for likely paths to failure in stochastic simulators. Together these argue for comparing against a simple likelihood-constrained search and testing correlations beyond marginal severity.

On the agent side, [Long et al.](https://arxiv.org/abs/2605.17036) study repeated LLM supply-chain runs and guardrails. [Joo, Cheon & Lee](https://arxiv.org/abs/2611.39259) test probabilistic typhoon warnings with a port disruption model. [Amar's MANGO Arena](https://arxiv.org/abs/2611.23613) shows why failed API calls and genuine zero orders must be logged separately. Treat these as related preprints. A defensible contribution to test is **fixed-severity search for policy-specific interactions, followed by causal replay and a fresh search against the repaired policy**. This focused scan cannot establish priority.

## 3. Model and data design

### Define a valid disaster before fitting a model

Represent a scenario as a short list of events. Each event specifies a type, affected node or edge, start, duration, magnitude and recovery profile. A deterministic function expands that list into arrays indexed by time and node. Store the base path, event list, policy version, public observations, messages, attempted actions, executed flows, costs and random seeds separately.

| Event | Simulator intervention | Invariant |
|---|---|---|
| Demand surge | Add a nonnegative pulse to an existing demand path after initialization. | Fix total additional units and cap the per-period increase. |
| Supplier restriction | Cap actual upstream dispatch. Track delayed quantities and release them through a capacity-limited queue. | Fix lost capacity relative to a nominal schedule. Conserve delayed units. State explicitly whether orders can be cancelled. |
| Delayed report | Deliver a timestamped past observation. | The true stock and physical pipeline continue evolving. Never reveal future demand. |
| Communication partition | Mask selected messages on an existing link and record recovery. | Limit link-periods offline. Distinguish missing, late and duplicate messages from valid zero orders. |

Use a **vector of budgets** such as added demand units, lost capacity units, delayed report-periods and offline link-periods. Match these separately across methods, including timing bounds and targeted nodes. Comparisons across incident types need explicit severity strata. A generator should never edit inventory balances or choose an agent's action.

For the first empirical extension, use the [typhoon repository's port methodology and data](https://github.com/HanseonJoo/How-LLM-Ordering-Agents-Respond-to-Imperfect-Typhoon-Warnings-in-a-Multi-Echelon-Supply-Chain/blob/63072b68b4f657b420f4b1d55568662b1eb61082/docs/port_reference_data.md) to estimate closure duration and recovery. Port calls are an indirect proxy for interruptions. They cannot calibrate private message loss. Label messaging assumptions as synthetic and vary them in sensitivity tests. Split by storm and port before building windows. Fit the prior only on training incidents. With scarce observations, retain an empirical event sampler and disclose any synthetic augmentation.

### Compare three generators

| Approach | How to build it | Critical comparison |
|---|---|---|
| Empirical sampler and cross-entropy search | Sample valid incident templates, score paired replays, fit categorical probabilities to elite schedules with smoothing, then resample. Enumerate any small search space. | This establishes how far a cheap search can get. The pilot's 13 offsets require no neural generator. |
| Conditional WGAN-GP | For a first model, sample incident type and location externally. A small temporal convolutional generator maps noise and context to continuous intensity/recovery profiles. Condition the critic on the same context and apply a gradient penalty on interpolated profiles. Keep discrete masks fixed during interpolation. | Compare the unguided model with candidate ranking by a learned failure score. Measure mode collapse, invalid outputs and sensitivity to the critic seed. A critic score alone is insufficient evidence of realism. |
| Guided diffusion over events | Use [categorical diffusion](https://arxiv.org/abs/2107.03006) for type, node, onset and duration. Mask a random subset of event fields during training and predict the clean fields from the remaining context. Use [Diffusion-TS](https://arxiv.org/abs/2403.01742) as a reference for continuous recovery curves if needed. | Start with a plain conditional sampler. Then add a guide trained from policy rollouts. Measure whether guidance finds more **distinct, verified** failures per simulation after including the cost of guide training. |

**Recommended implementation.** Start with discrete event schedules. Pilot results suggest that moving the same missed messages by one period can matter more than changing the shape of a demand curve. Use fixed magnitudes during this phase. A conditional GAN becomes particularly useful once enough continuous disruption traces exist to model their shape.

### Train the guide without differentiating through agents

1. Sample candidate schedules from the reference model. Replay each on several independent backgrounds under a frozen target policy and a reference policy. Save all four counterfactuals. For interaction-specific discovery, use `J = I(target) − I(reference)` as a ranking signal and require positive target interaction plus a minimum absolute shortage. This avoids rewarding a schedule solely because the reference improves.
2. Corrupt these event records with the same masks used in training. Fit a predictor of expected `J` given partially revealed events, context, policy identity and noise level. Split by original schedule family before corruption to keep near-duplicates apart. Check ranking quality on unseen schedules.
3. At a reverse step, discard illegal choices. For each feasible token `v` use `log pθ(v | partial schedule, context) + λ × predicted J(after v)`, then normalize and sample. This proposed discrete steering rule is an adaptation of guided sampling. Set λ to zero for the unguided control. Reserve enough budget for all remaining fields and reject infeasible completions.
4. Score completed schedules in the actual simulator. Log proposed versus realized scores, rejected candidates and duplicate events. Keep the generator blind to unrevealed path noise. A separate experiment can study adaptive adversaries that observe public history.
5. Freeze selected scenarios, swap one rule at a time, and repeat against unseen policies and networks. Test robustness on both the old failures and a **new search** against the changed policy. The pilot only covers replay.

## 4. What would count as success?

- **Discovery.** Compare hand-designed cases, uniform feasible sampling, cross-entropy search, unguided GAN/diffusion and guided proposals under equal total simulator calls. Count every path, counterfactual and policy evaluation, including guide training. Report offline cost separately, plus wall time, LLM calls and best validated score versus budget.
- **Plausibility and coverage.** Check feasibility, duration and recovery distributions, co-occurrence, autocorrelation, nearest training events and duplicate rates. Cluster by failure mechanism such as a missing replenishment, a duplicate order or allocation starvation. Report distinct verified failures per 1,000 calls.
- **Robustness.** Report fill rate, cumulative shortage cost, total cost, worst observed shortage, mean loss in the worst 5% of held-out paths and recovery time. Estimate ordinary tail risk on untouched representative paths. Adversarial samples overrepresent failures. Report their scores separately.
- **Transfer and uncertainty.** Freeze thresholds and schedules on discovery data. Hold out network structures, nodes, generator seeds and at least one alternative policy. Repeat LLM decisions on identical paths and log provider failures separately. Use paired path intervals and cluster by incident for shared real-world events. Preserve clean service and cost within a tolerance chosen before adaptation.

A successful result could be a simple search that beats both neural approaches at equal budget. If the generators add little, the replay benchmark, failure analysis and robustness evaluation remain useful capstone results.

### Evidence scope

Focused research scan dated 17 December 2026. I used alphaXiv MCP to review the relevant text from all five saved papers and search for adversarial inventory control, supply-chain stress testing, GAN disruption scenarios and multi-agent ordering under disruptions. I checked bibliographic details against arXiv and Crossref and inspected GitHub source files. The general web search service returned decoding errors, so this is a targeted review with limited journal coverage. Sources were selected for direct overlap with the simulator, event modeling, policy guidance or validation. Numerical pilot findings come from the local runs above. Suggested model designs are untested.
