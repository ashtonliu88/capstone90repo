"""CPU pilot with the upstream simulator. Run from anywhere with Python 3.10."""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "Neural_inventory_control"
OUT = HERE / "results"
sys.path.insert(0, str(UPSTREAM))
sys.dont_write_bytecode = True
os.environ.setdefault("MPLBACKEND", "Agg")
from data_handling import Scenario
from environment import Simulator
from neural_networks import NeuralNetworkCreator

HORIZON, WARMUP = 80, 30
SPIKE, DURATION, INCREMENT = 48, 2, 5
OFFSETS = range(-6, 7)
# Each test row is a separate path. Both experiments use the same sample sizes.
SIZES = {"discovery": 256, "evaluation": 1024, "transfer": 1024}


def config(section, name):
    return yaml.safe_load((UPSTREAM / "config_files" / section / (name + ".yml")).read_text())


def make_scenario(setting, split):
    cfg = config("settings", setting)
    seeds = cfg["seeds"].copy()
    # Keep network attributes fixed, change exogenous noise and initial states.
    if split == "transfer":
        cfg["problem_params"]["n_stores"] = 3
    delta = {"discovery": 10000, "evaluation": 20000, "transfer": 30000}[split]
    for key in ("demand", "initial_inventory"):
        seeds[key] += delta
    scenario = Scenario(HORIZON, cfg["problem_params"], cfg["store_params"],
                        cfg["warehouse_params"], cfg["echelon_params"], SIZES[split],
                        defaultdict(lambda: None, cfg["observation_params"]), seeds)
    # The upstream initializer estimates the mean from the entire batch. Supply
    # the known nominal means instead so future draws cannot affect any start state.
    nominal = torch.as_tensor(scenario.store_params["demand"]["mean"]).reshape(1, -1, 1)
    scenario.initial_inventories = scenario.generate_initial_inventories(
        scenario.problem_params, scenario.store_params, nominal, scenario.lead_times,
        seeds["initial_inventory"])
    return scenario


def interval(x):
    """Paired/path-level normal approximation for the mean, not a prediction interval."""
    x = x.double()
    mean, half = x.mean().item(), 1.96 * x.std().item() / len(x) ** 0.5
    return {"mean": mean, "lo95": mean - half, "hi95": mean + half}


def run(scenario, data, policy, record=False):
    """Only current public observations reach the policy. Return per-path totals."""
    sim = Simulator(device="cpu")
    obs, _ = sim.reset(HORIZON, scenario.problem_params, data, scenario.observation_params)
    totals = torch.zeros(len(data["demands"]), 4, dtype=torch.float64)
    trace = []
    for t in range(HORIZON):
        action = policy(obs, t)
        stock = obs["store_inventories"]
        demand = data["demands"][:, :, t]
        sold = torch.minimum(stock[:, :, 0], demand)
        shortage = demand - sold
        penalty = (shortage * obs["underage_costs"]).sum(1)
        expected = penalty + ((stock[:, :, 0] - sold) * obs["holding_costs"]).sum(1)
        shipments = action["stores"].sum(2)
        after = stock.sum(2) - sold + shipments
        if "warehouses" in action:
            wh = obs["warehouse_inventories"]
            dispatched = action["stores"].sum(1)
            assert (dispatched <= wh[:, :, 0] + 1e-4).all()
            expected += ((wh[:, :, 0] - dispatched).clamp_min(0)
                         * obs["warehouse_holding_costs"]).sum(1)
            after_wh = wh.sum(2) - dispatched + action["warehouses"].sum(2)
        assert all(torch.isfinite(a).all() and (a >= 0).all() for a in action.values())
        if record and SPIKE - 7 <= t < SPIKE + 14:
            trace.append([t, *[v[:, 0].mean().item() for v in
                               (demand, stock[:, :, 0], shipments, shortage)]])
        obs, cost, done, _, _ = sim.step(action)
        torch.testing.assert_close(cost, expected, atol=2e-4, rtol=1e-5)
        torch.testing.assert_close(obs["store_inventories"].sum(2), after, atol=2e-4, rtol=1e-5)
        if "warehouses" in action:
            torch.testing.assert_close(obs["warehouse_inventories"].sum(2), after_wh,
                                       atol=2e-4, rtol=1e-5)
        if t >= WARMUP:
            totals += torch.stack((cost, penalty, shortage.sum(1), demand.sum(1)), 1)
        assert bool(done) == (t == HORIZON - 1)
    return totals, trace


def metrics(totals, stores):
    cost, penalty, lost, demand = totals.T
    return {"cost_per_store_period": interval(cost / ((HORIZON - WARMUP) * stores)),
            "shortage_cost_per_network_path": interval(penalty),
            "unit_fill_rate": (1 - lost.sum() / demand.sum()).item(),
            "mean_cost_worst_5pct_paths_per_store_period":
                cost.topk(int(np.ceil(0.05 * len(cost)))).values.mean().item()
                / ((HORIZON - WARMUP) * stores)}


def single_store():
    def order_up_to(target):
        def policy(obs, t):
            x = obs["store_inventories"].sum(2, keepdim=True)
            return {"stores": (target - x).clamp_min(0).round()}
        return policy

    discovery = make_scenario("one_store_lost", "discovery")
    bank = discovery.get_data()
    grid = {k: run(discovery, bank, order_up_to(k))[0][:, 0].mean().item()
            for k in range(18, 39)}
    best = min(grid, key=grid.get)
    assert best not in (18, 38)
    test = make_scenario("one_store_lost", "evaluation")
    hyp = config("policies_and_hyperparams", "vanilla_one_store")
    model = NeuralNetworkCreator().create_neural_network(test, hyp["nn_params"], device="cpu")
    checkpoint = torch.load(UPSTREAM / hyp["trainer_params"]["load_model_path"],
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    data = test.get_data()
    neural, _ = run(test, data, lambda obs, t: {"stores": model(obs)["stores"].round()})
    rule, _ = run(test, data, order_up_to(best))
    return {"stock_target": best, "neural": metrics(neural, 1), "base_stock": metrics(rule, 1),
            "neural_minus_base_stock_per_period":
                interval((neural[:, 0] - rule[:, 0]) / (HORIZON - WARMUP))}


def request_policy(scenario, blackout_start, fallback, node):
    # Store i only uses its own inventory position, lead time and fixed demand parameters.
    demand = scenario.store_params["demand"]
    mu, sd = [torch.tensor(demand[k], dtype=torch.float) for k in ("mean", "std")]
    lead = scenario.lead_times.squeeze(2).float()
    target = mu * (lead + 1) + 1.28 * sd * (lead + 1).sqrt()
    # Fixed warehouse buffer. Both policies have the same information and constraints.
    wh_target = (scenario.warehouse_lead_times.float() + 1) * mu.sum() + 2 * sd.sum()

    def policy(obs, t):
        requests = (target - obs["store_inventories"].sum(2)).clamp_min(0)
        if blackout_start is not None and blackout_start <= t < blackout_start + DURATION:
            # Only the targeted request is dropped. Dispatches still enter its pipeline.
            requests[:, node] = mu[node] if fallback else 0.0
        wh = obs["warehouse_inventories"]
        fraction = (wh[:, :, 0] / requests.sum(1, keepdim=True).clamp_min(1e-8)).clamp(0, 1)
        orders = (wh_target - wh.sum(2)).clamp_min(0)
        return {"stores": (requests * fraction).unsqueeze(2), "warehouses": orders.unsqueeze(2)}
    return policy


def stress(split, fallback=False, selected=None):
    s = make_scenario("one_warehouse_lost_demand", split)
    node = 1 if split == "transfer" else 0
    stores = s.problem_params["n_stores"]
    clean = s.get_data()
    # Freeze all initial inventory before intervening. Scenario normally uses full-trace
    # mean demand to initialize stores, so rebuilding after a shock would leak information.
    surge = dict(clean, demands=clean["demands"].clone())
    surge["demands"][:, node, SPIKE:SPIKE + DURATION] += INCREMENT
    torch.testing.assert_close((surge["demands"] - clean["demands"]).sum((1, 2)),
                               torch.full((SIZES[split],), float(INCREMENT * DURATION)))
    base, _ = run(s, clean, request_policy(s, None, fallback, node))
    spike, _ = run(s, surge, request_policy(s, None, fallback, node))
    rows, paths, traces = [], {}, []
    for offset in OFFSETS:
        policy = request_policy(s, SPIKE + offset, fallback, node)
        drop, _ = run(s, clean, policy)
        both, trace = run(s, surge, policy, record=split == "evaluation" and offset == selected)
        # Interaction in network shortage penalties. Paired on the same exogenous path.
        interaction = both[:, 1] - spike[:, 1] - drop[:, 1] + base[:, 1]
        paths[offset] = (interaction, both)
        rows.append([split, "mean" if fallback else "zero", offset,
                     *[v[:, 1].mean().item() for v in (base, spike, drop, both)],
                     interaction.mean().item(), both[:, 0].mean().item()])
        traces.extend([["mean" if fallback else "zero", *row] for row in trace])
    if selected is None:
        return max(paths, key=lambda o: paths[o][0].mean().item()), rows
    chosen, combined = paths[selected]
    uniform = torch.stack([x[0] for x in paths.values()]).mean(0)
    uniform_raw = torch.stack([x[1][:, 1] for x in paths.values()]).mean(0)
    return ({"stores": stores, "target_store": node, "lead_time": int(s.lead_times[0, node, 0]),
             "clean": metrics(base, stores), "combined": metrics(combined, stores),
             "interaction": interval(chosen), "uniform_interaction": interval(uniform),
             "selected_minus_uniform_interaction": interval(chosen - uniform),
             "selected_minus_uniform_shortage_cost": interval(combined[:, 1] - uniform_raw)},
            combined, rows, traces)


def table(name, header, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(501)
    OUT.mkdir(exist_ok=True)
    single = single_store()
    offset, discovery = stress("discovery")
    zero, unprotected, zero_rows, trace = stress("evaluation", selected=offset)
    mean, protected, mean_rows, backup = stress("evaluation", fallback=True, selected=offset)
    transfer, raw, other_rows, _ = stress("transfer", selected=offset)
    transfer_mean, fixed, other_mean_rows, _ = stress("transfer", fallback=True, selected=offset)
    result = {"samples": SIZES, "periods": HORIZON, "warmup": WARMUP,
              "one_store": single, "selected_offset": offset,
              "zero_on_missing": zero, "mean_on_missing": mean,
              "fallback_minus_zero_total_cost": interval(protected[:, 0] - unprotected[:, 0]),
              "fallback_minus_zero_shortage_cost": interval(protected[:, 1] - unprotected[:, 1]),
              "transfer": {"zero_on_missing": transfer, "mean_on_missing": transfer_mean,
                           "fallback_minus_zero_total_cost": interval(fixed[:, 0] - raw[:, 0]),
                           "fallback_minus_zero_shortage_cost": interval(fixed[:, 1] - raw[:, 1])}}
    table("timing.csv", "split missing_request offset clean surge_only drop_only both interaction total_cost_both",
          discovery + zero_rows + mean_rows + other_rows + other_mean_rows)
    table("trace.csv", "missing_request period demand on_hand dispatched lost", trace + backup)
    (OUT / "pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
