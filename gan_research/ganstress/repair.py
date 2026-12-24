"""Repair a policy on discovered failures, then attack the repaired policy with a new search.

Mixed ordinary and failure paths, with a clean-cost tolerance fixed in advance, because naive
mixing hurt normal performance in Rempe et al. 2022 (Table 3). The repaired policy is frozen
before the new attack (Athalye et al. 2018, sec. 6.3). Replaying old failures is only the weak
test: in Gleave et al. 2020 (sec. 6) a fine-tuned victim beat the old attacker and lost to a new one.
"""
import itertools

import torch

from .replay import Policy, Scenarios, nothing, rollout

TOLERANCE = 0.02                          # allowed rise in ordinary total cost
GRID = dict(z_store=(0.5, 0.7, 0.9, 1.1, 1.28, 1.5, 1.8), z_wh=(-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
            fallback=(0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0))


def join(parts):
    return Scenarios(*(torch.cat([getattr(p, f) for p in parts]) for f in ("demand", "loss", "drop")))


def choose(bank, failures=None, start=None, weight=0.5):
    """Exhaustive grid over three policy parameters.

    Without failures: the policy with the lowest ordinary cost. With failures: the lowest mix of
    ordinary and failure-path cost, with ordinary cost at most TOLERANCE above the start policy's."""
    ordinary = nothing(1, bank.stores)
    cost = lambda p, sc: rollout(bank, p, sc, check=False)[0][:, :, 0].mean(1)
    limit = float("inf") if failures is None else (1 + TOLERANCE) * cost(start, ordinary)[0]
    sc, best, choice = ordinary if failures is None else join([ordinary, failures]), float("inf"), None
    for values in itertools.product(*GRID.values()):
        p = Policy(**dict(zip(GRID, values)))
        if failures is None and p.fallback > 0:      # never used on ordinary paths
            continue
        c = cost(p, sc)
        value = c[0] if failures is None else (1 - weight) * c[0] + weight * c[1:].mean()
        if c[0] <= limit and value < best:
            best, choice = value.item(), p
    return choice


def service(bank, policy, sc):
    """Mean cost, shortage penalty, fill rate and worst-5% cost over scenarios and paths."""
    t = rollout(bank, policy, sc, check=False)[0].flatten(0, 1)
    cost = t[:, 0]
    return dict(total_cost=cost.mean().item(), shortage=t[:, 1].mean().item(),
                fill=(1 - t[:, 2].sum() / t[:, 3].sum()).item(),
                worst5_cost=cost.topk(max(1, len(cost) // 20)).values.mean().item())
