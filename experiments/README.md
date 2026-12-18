# Running and understanding the inventory baseline

**Keep the clone for inventory accounting, fast experiments and central policy comparisons.** Its warehouse neural network sees every store's stock and decides every allocation. Testing a communication failure requires a separate decision layer. The pilot adds a small one outside the upstream repository. See the [capstone research and implementation plan](../plansanddocs/adversarial_environments.md).

## Reproduce from the project root

Tested on Apple silicon with Python 3.10.13, PyTorch 2.9.1, one Torch CPU thread and the [upstream commit 7be6b49](https://github.com/MatiasAlvo/Neural_inventory_control/tree/7be6b49f92025b245c080136b2dbbd470036ed94). The upstream directory is a separate Git checkout. If moving this project to a new machine, place that revision in `Neural_inventory_control/` beside `experiments/`.

The local `.venv` is ready. On a fresh checkout, create it and install the experiment dependencies first.

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r experiments/requirements.txt
```

```sh
.venv/bin/python experiments/smoke.py
.venv/bin/python -B experiments/test_baseline.py
.venv/bin/python experiments/baseline.py
.venv/bin/python experiments/plot.py
```

No GPU, API keys or external datasets are required for these experiments. The commands regenerate the files under `experiments/results/`. [smoke.py](smoke.py) uses a temporary copy of the upstream scripts, settings and saved weights. [baseline.py](baseline.py) imports the original simulator directly. The pilot changes the decisions and observations passed through the simulator, leaving its inventory equations intact.

## What ran

| Run | Evidence | What it establishes |
|---|---|---|
| Upstream single-store `test` with the shipped checkpoint | [Log](results/smoke.txt) · 6.9934 cost per period | The trained policy loads and executes with rounded orders on 256 paths. |
| Upstream `train` with one warehouse and five stores | [Log](results/smoke.txt) · validation loss 43.40 → 36.27 → 33.68 | Gradients and optimization work for this setting. Three epochs establish operability only. |
| Paired one-store evaluation | [Results](results/pilot.json) · neural 6.8073, base stock 7.2631 | With 1,024 fresh paths the checkpoint beats this tuned simple rule on average cost. |
| Paired warehouse stress test | [Timing sweep](results/timing.csv) · [event trace](results/trace.csv) | Scripted store requests and a warehouse allocator expose a timing-dependent failure. The three-epoch model plays no role here. |

The smoke runs use 256 paths per split in batches of 128, 80 periods, 30 ignored when reporting cost, seed 501 for Torch and the original scenario seeds. The upstream one-store test normally requests 32,768 paths of 5,000 periods. This is a scaled check. The main paired evaluation uses different seeds, sizes and initialization, which explains why the two single-store estimates differ.

## Read the clone in this order

1. [One-store settings](../Neural_inventory_control/config_files/settings/one_store_lost.yml) specify Poisson demand with mean 5, lead time 4, holding cost 1 and lost-sale penalty 9. [Warehouse settings](../Neural_inventory_control/config_files/settings/one_warehouse_lost_demand.yml) specify five stores with correlated, nonnegative clipped normal demand, correlation parameter 0.5, store lead times 2 or 3, and warehouse lead time 3.
2. [data_handling.py](../Neural_inventory_control/data_handling.py) builds `Scenario`. Demand is indexed by path, store and time. Store inventory is indexed by path, store and pipeline slot. Slot zero is on hand. Later slots contain incoming stock. The default initializer uses the batch's full-horizon demand mean. The pilot supplies known nominal means for initialization, then changes only demand or request delivery. The single-store generator also shifts its demand seed internally.
3. [neural_networks.py](../Neural_inventory_control/neural_networks.py) defines `VanillaOneStore` near line 195, `BaseStock` near 216 and `VanillaWarehouse` near 358. The first maps the inventory vector to a nonnegative order. Base stock orders the positive gap to a target. The warehouse network jointly chooses feasible store shipments and replenishment. One network with five outputs for stores is still one decision maker.
4. [environment.py](../Neural_inventory_control/environment.py) implements `reset`, `step` and pipeline updates near lines 24, 110 and 391. Orders are chosen before current demand is revealed. With on-hand stock 6 and demand 9, three units are lost and the store incurs 27 units of penalty. A new order cannot rescue that sale. An order with lead time 4 placed at period 0 first becomes usable at period 4. With warehouses, dispatches leave the warehouse now and reach stores later. The policy must respect available stock.
5. [trainer.py](../Neural_inventory_control/trainer.py) rolls out paths, sums costs and backpropagates through continuous actions. In these settings “reward” is a cost to minimize. It includes holding and lost-sale penalties. Reported cost divides by paths, scored periods and stores. The training objective also counts warm-up periods. See `simulate_batch` near line 181 and `do_one_epoch` near 143.
6. [baseline.py](baseline.py) exposes the paired replay loop. In `request_policy` each store's request depends only on its own position and fixed parameters. The warehouse sees delivered requests, rations proportionally if necessary and orders upstream independently. The code vectorizes the rules. It does not run separate LLM processes.

## Reproduction traps

- In [main_run.py](../Neural_inventory_control/main_run.py) lines 124–145, `test` loads weights only if `load_previous_model` is true. The supplied one-store YAML defaults to false. The checkpoint was saved on CUDA. The loader near `trainer.py` line 305 fails on CPU without `map_location="cpu"`. Both runners use CPU mapping and restricted weight loading.
- The current `train` branch skips the separate `elif` test branch. Evaluate explicitly. Use `vanilla_warehouse` with `one_warehouse_lost_demand`. The similarly named `vanilla_one_warehouse` configuration refers to a key absent from the architecture mapping at this commit.
- The trainer attaches `internal_data` to the observation for special benchmarks. That contains future demands. Never forward it to an agent, feature extractor or prompt. The pilot uses public observations and controls which request reaches the warehouse. Separate observation filters are necessary for genuinely decentralized policies.
- Upstream lead times determine pipeline indexing. Changing one on the fly does not hold cargo already in transit. Implement a queue for blocked arrivals, define what happens to delayed units and check conservation. Do not silently discard or duplicate them.

## Pilot protocol

Each bank has 80 periods, scored from 30 through 79 inclusive. The discovery, evaluation and transfer banks add 10,000, 20,000 and 30,000 respectively to the upstream training demand and initialization seeds. The three-store transfer uses the same family of parameters with a different target store. Each scenario is fixed before rollout. Policies never see the schedule.

**Single store.** Select the integer target minimizing mean total cost among 18–38 on 256 discovery paths. Target 28 won. Round both policies' orders to match upstream Poisson testing. On 1,024 evaluation paths the neural minus base-stock difference is −0.456 per period, with an approximate paired 95% interval of [−0.490, −0.422]. Unit fill rates were 93.89% and 93.92%. This cost advantage does not establish better service.

**Warehouse.** For nominal demand mean μ, standard deviation σ and delivery delay L, each store requests the gap to `μ(L+1) + 1.28 σ √(L+1)`. The warehouse targets `(Lw+1) Σμ + 2 Σσ` before dispatch. These are illustrative buffers. Store 0 receives five additional units of demand in each of periods 48 and 49. Two consecutive requests from that same store are lost starting at one of 13 offsets from −6 through +6. A dropped request is never re-sent as an old order. Normal future requests use updated stock positions. The fallback substitutes the nominal mean, subject to stock availability. Physical shipping stays open.

Every offset is replayed with both shocks, each shock alone, and neither. The score isolates excess network shortage penalties beyond the sum of individual effects. The selected offset maximizes the average discovery score. The uniform comparator averages all offsets per path exactly. This compares exhaustive search with the expected score of one uniform draw. It gives the search more evaluations. See [analysis and proposed controls](../plansanddocs/adversarial_environments.md).

[Tests](test_baseline.py) cover delivery timing, identical no-outage behavior and prefix invariance when future demand changes. Every pilot rollout also checks shipment feasibility, store and warehouse inventory balance, reported costs and termination. Intervals are mean ± 1.96 paired path standard errors conditional on the chosen schedule, fixed parameters and policies. No variation over model training runs or real networks is captured.

**Output units.** In [timing.csv](results/timing.csv) the four event columns and interaction are mean network shortage penalties per 50-period scored path. `total_cost_both` includes holding costs. In [trace.csv](results/trace.csv) each value is averaged across held-out paths at store 0. Dispatch measures the amount leaving the warehouse. The store receives it after the delivery delay. In [pilot.json](results/pilot.json) fill is total units served divided by total demand. The empirical worst 5% cost averages the 52 most expensive of 1,024 paths.
