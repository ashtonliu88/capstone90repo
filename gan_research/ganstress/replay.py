"""Replay disruption scenarios through the unmodified upstream inventory simulator.

A scenario never edits inventory balances or picks an agent's action. It changes only
exogenous inputs (demand, supplier capacity) and which store requests are delivered.
See plansanddocs/adversarial_environments.md, section 3.
"""
import copy
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "baselinesimulation"
sys.path.insert(0, str(UPSTREAM))
os.environ.setdefault("MPLBACKEND", "Agg")
from data_handling import Scenario  # noqa: E402
from environment import Simulator  # noqa: E402

HORIZON, WARMUP = 80, 30          # same protocol as experiments/baseline.py
CAPACITY_MULT = 1.5               # nominal supplier capacity / mean network demand


@dataclass
class Bank:
    """Independent background demand paths for one network. Contains no disruption."""
    data: dict
    problem: dict
    obs_params: dict
    mu: torch.Tensor
    sd: torch.Tensor

    @property
    def stores(self):
        return len(self.mu)

    @property
    def paths(self):
        return len(self.data["demands"])

    @property
    def lead(self):
        return self.data["lead_times"][0, :, 0]

    def subset(self, n):
        return Bank({k: v[:n] for k, v in self.data.items()}, self.problem, self.obs_params,
                    self.mu, self.sd)


def make_bank(paths, seed_offset, stores=5):
    """Upstream S7-style network. Offsets move only demand noise and initial stock."""
    path = UPSTREAM / "config_files" / "settings" / "one_warehouse_lost_demand.yml"
    cfg = yaml.safe_load(path.read_text())
    cfg["problem_params"]["n_stores"] = stores
    seeds = dict(cfg["seeds"])
    for key in ("demand", "initial_inventory"):
        seeds[key] += seed_offset
    obs_params = defaultdict(lambda: None, cfg["observation_params"])
    s = Scenario(HORIZON, cfg["problem_params"], cfg["store_params"], cfg["warehouse_params"],
                 cfg["echelon_params"], paths, obs_params, seeds)
    demand = s.store_params["demand"]
    # As in the pilot: initialise from known means so no future draw affects the start state.
    nominal = torch.as_tensor(demand["mean"]).reshape(1, -1, 1)
    s.initial_inventories = s.generate_initial_inventories(
        s.problem_params, s.store_params, nominal, s.lead_times, seeds["initial_inventory"])
    return Bank(s.get_data(), s.problem_params, obs_params,
                torch.tensor(demand["mean"], dtype=torch.float),
                torch.tensor(demand["std"], dtype=torch.float))


@dataclass
class Policy:
    """Local store requests plus a warehouse allocator, as in experiments/baseline.py.

    z_store, z_wh  safety factors for store and warehouse order-up-to targets
    fallback       share of a store's mean demand shipped when its request is missing
                   (0 = skip rule, 1 = mean rule)
    """
    z_store: torch.Tensor = 1.28
    z_wh: torch.Tensor = 2.0
    fallback: torch.Tensor = 0.0

    def store_target(self, bank):
        lead = bank.lead.float()
        return bank.mu * (lead + 1) + self.z_store * bank.sd * (lead + 1).sqrt()

    def warehouse_target(self, bank):
        lead = bank.data["warehouse_lead_times"][0, 0]
        return (lead + 1) * bank.mu.sum() + self.z_wh * bank.sd.sum()


@dataclass
class Scenarios:
    """K scenarios. demand [K,S,T] units added, loss [K,T] share of capacity lost,
    drop [K,S,T] True where a store's request is lost."""
    demand: torch.Tensor
    loss: torch.Tensor
    drop: torch.Tensor

    def __len__(self):
        return len(self.demand)

    def only(self, shock=True, messages=True):
        """Counterfactual copy with the physical shock and/or the message loss removed."""
        return Scenarios(self.demand if shock else torch.zeros_like(self.demand),
                         self.loss if shock else torch.zeros_like(self.loss),
                         self.drop if messages else torch.zeros_like(self.drop))

    def pick(self, index):
        return Scenarios(self.demand[index], self.loss[index], self.drop[index])


def nothing(k, stores):
    return Scenarios(torch.zeros(k, stores, HORIZON), torch.zeros(k, HORIZON),
                     torch.zeros(k, stores, HORIZON, dtype=torch.bool))


def rollout(bank, policy, sc, capacity_mult=CAPACITY_MULT, check=True, record=False):
    """Replay every scenario on every path. Returns totals [K, P, 4] and an optional trace.

    totals: cost, shortage penalty, lost units, demand units, summed over scored periods.
    """
    k, p, s = len(sc), bank.paths, bank.stores
    tile = lambda x: x.repeat(k, *[1] * (x.dim() - 1))
    spread = lambda x: x.repeat_interleave(p, 0)
    data = {key: tile(v) for key, v in bank.data.items()}
    # Demand cannot go below zero, so a slump is clipped at the realised demand.
    data["demands"] = (data["demands"] + spread(sc.demand)).clamp_min(0)
    loss, drop = spread(sc.loss), spread(sc.drop)
    sim = Simulator(device="cpu")
    obs, _ = sim.reset(HORIZON, bank.problem, data, copy.copy(bank.obs_params))
    target, wh_target = policy.store_target(bank), policy.warehouse_target(bank)
    capacity = capacity_mult * bank.mu.sum()
    owed = torch.zeros(k * p, 1)                      # ordered upstream, not yet dispatched
    totals, trace = 0.0, []
    for t in range(HORIZON):
        requests = (target - obs["store_inventories"].sum(2)).clamp_min(0)
        requests = torch.where(drop[:, :, t], policy.fallback * bank.mu, requests)
        wh = obs["warehouse_inventories"]
        fraction = (wh[:, :, 0] / requests.sum(1, keepdim=True).clamp_min(1e-8)).clamp(0, 1)
        ship = requests * fraction
        order = (wh_target - wh.sum(2) - owed).clamp_min(0)
        # Capacity-limited queue: delayed units are owed and released later, never destroyed.
        available = capacity * (1 - loss[:, t:t + 1]) if capacity_mult != float("inf") else owed + order
        sent = torch.minimum(owed + order, available)
        new_owed = owed + order - sent
        stock, demand = obs["store_inventories"], data["demands"][:, :, t]
        lost = (demand - stock[:, :, 0]).clamp_min(0)
        penalty = (lost * obs["underage_costs"]).sum(1)
        if check:
            before = stock.sum((1, 2)) + wh.sum((1, 2)) + owed.sum(1)
            assert (ship.sum(1) <= wh[:, 0, 0] + 1e-3).all() and (sent <= available + 1e-3).all()
        obs, cost, _, _, _ = sim.step({"stores": ship.unsqueeze(2), "warehouses": sent.unsqueeze(2)})
        if check:
            after = obs["store_inventories"].sum((1, 2)) + obs["warehouse_inventories"].sum((1, 2)) + new_owed.sum(1)
            torch.testing.assert_close(after, before + order.sum(1) - (demand - lost).sum(1),
                                       atol=5e-3, rtol=1e-4)
        owed = new_owed
        if t >= WARMUP:
            totals = totals + torch.stack((cost, penalty, lost.sum(1), demand.sum(1)), 1)
        if record:
            trace.append(torch.stack([x.reshape(k, p, -1).mean(1) for x in
                                      (demand, stock[:, :, 0], ship, lost)], -1))
    return totals.reshape(k, p, 4), (torch.stack(trace, 1) if record else None)
