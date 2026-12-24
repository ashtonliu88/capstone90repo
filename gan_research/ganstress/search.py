"""Equal-budget search for coordination failures.

Every method shares one genome, one feasibility projection, one optimiser and one budget
meter. Methods differ only in how a latent vector becomes a disruption shape:
  free        softmax of free logits (feasible, no realism prior)
  parametric  onset, peak, geometric decay (AR(1) recovery of Jain et al. 2022)
  resample    a jittered real training profile
  gan         the frozen conditional WGAN-GP
Latent-space search over a frozen generator follows Bontrager et al. 2018 (Alg. 1); the prior
penalty follows Corso et al. 2021 (Eq. 10) and Rempe et al. 2022 (Eq. 7, 10).
"""
from dataclasses import dataclass, field

import torch

from .data import T
from .gan import mask_of
from .replay import Policy, Scenarios, nothing, rollout

ONSET, DROP_LEN = 48, 2                   # as in the pilot
OFFSETS = torch.arange(-5, 13)            # request loss relative to shock onset
LAGS = torch.arange(-4, 5)                # capacity-loss onset relative to surge onset
SURGE_UNITS, SURGE_CAP = 10.0, 5.0        # same added units and per-period cap as the pilot
LOSS_PERIODS, LOSS_CAP = 2.0, 1.0         # lost capacity, in periods of nominal capacity
TASKS = {"surge": (0,), "capacity": (2,), "compound": (0, 2)}


def project(shape, budget, cap):
    """Scale to an exact budget and cap, moving overflow onto the other active periods."""
    x = shape * budget
    for _ in range(T):
        over = (x - cap).clamp_min(0).sum(1, keepdim=True)
        x = x.clamp_max(cap)
        room = (cap - x) * (shape > 0)
        x = x + over * room / room.sum(1, keepdim=True).clamp_min(1e-9)
    return x


# ---------- shape sources ----------

def masked_softmax(logits, duration):
    return torch.softmax(logits.masked_fill(mask_of(duration) == 0, -1e9), 1)


class Free:
    dim = T

    def __call__(self, u, kind, area, duration):
        return masked_softmax(1.5 * u, duration)


class Parametric:
    """u0 sets the peak position (early peaks favoured), u1 the decay rate."""
    dim = 2

    def __call__(self, u, kind, area, duration):
        t = torch.arange(T)[None].float()
        peak = torch.sigmoid(u[:, :1] - 1.0) * (duration[:, None] - 1)
        decay = 0.3 + 0.65 * torch.sigmoid(u[:, 1:2])
        x = torch.where(t >= peak, decay ** (t - peak), 0.3 ** (peak - t)) * mask_of(duration)
        return x / x.sum(1, keepdim=True)


class Resample:
    """Nearest real training profile in (type, duration, area), stretched to the duration."""
    dim = 1

    def __init__(self, train):
        self.train = train

    def __call__(self, u, kind, area, duration):
        p, out = self.train, []
        for ui, a, d in zip(u[:, 0], area, duration):
            i = torch.where(p.type == kind)[0]
            gap = (p.duration[i] - d).abs() + (p.area[i].log() - a.log()).abs()
            near = i[gap.argsort()[:12]]
            j = near[int(torch.special.ndtr(ui) * 12) % 12]
            old = p.shape[j, :p.duration[j]][None, None]
            new = torch.nn.functional.interpolate(old, size=int(d), mode="linear", align_corners=True)[0, 0]
            out.append(torch.cat([new, torch.zeros(T - int(d))]))
        x = torch.stack(out).clamp_min(1e-4) * mask_of(duration)
        return x / x.sum(1, keepdim=True)


# ---------- genome ----------

@dataclass
class Genome:
    u: torch.Tensor                        # [K, n_shapes * dim]
    cat: dict = field(default_factory=dict)  # name -> category index [K]

    def pick(self, i):
        return Genome(self.u[i], {k: v[i] for k, v in self.cat.items()})

    @staticmethod
    def join(a, b):
        return Genome(torch.cat([a.u, b.u]), {k: torch.cat([a.cat[k], b.cat[k]]) for k in a.cat})


class Space:
    """Decision space for one task, network and shape source."""

    def __init__(self, task, source, train, mu):
        self.kinds, self.source, self.mu = TASKS[task], source, mu
        self.dim = source.dim * len(self.kinds)
        self.prior = {"store": torch.ones(len(mu)), "offset": torch.ones(len(OFFSETS))}
        if len(self.kinds) > 1:
            self.prior["lag"] = torch.ones(len(LAGS))
        for kind in self.kinds:            # duration given severity, from real training events only
            i = train.type == kind
            area = SURGE_UNITS / mu.mean() if kind == 0 else torch.tensor(LOSS_PERIODS)
            w = torch.exp(-(train.area[i].log() - area.log()) ** 2 / (2 * 0.35 ** 2))
            p = torch.zeros(T + 1).index_add_(0, train.duration[i], w)
            least = 1 + int((SURGE_UNITS / SURGE_CAP) if kind == 0 else LOSS_PERIODS / LOSS_CAP)
            p[:least] = 0
            self.prior[f"duration{kind}"] = p
        self.prior = {k: v / v.sum() for k, v in self.prior.items()}

    def sample(self, n, gen, mean=None, std=None, probs=None):
        u = torch.randn(n, self.dim, generator=gen)
        if mean is not None:
            u = mean + std * u
        probs = probs or self.prior
        return Genome(u, {k: torch.multinomial(p, n, True, generator=gen) for k, p in probs.items()})

    def shapes(self, g):
        """Budget-exact profiles, one [K,T] tensor per incident kind."""
        out = []
        for j, kind in enumerate(self.kinds):
            u = g.u[:, j * self.source.dim:(j + 1) * self.source.dim]
            d = g.cat[f"duration{kind}"]
            area = SURGE_UNITS / self.mu[g.cat["store"]] if kind == 0 else torch.full((len(u),), LOSS_PERIODS)
            shape = self.source(u, kind, area, d)
            out.append(project(shape, *((SURGE_UNITS, SURGE_CAP) if kind == 0 else (LOSS_PERIODS, LOSS_CAP))))
        return out

    def build(self, g):
        """Expand a genome into simulator inputs."""
        k = len(g.u)
        sc, row = nothing(k, len(self.mu)), torch.arange(k)
        for kind, x in zip(self.kinds, self.shapes(g)):
            if kind == 0:
                sc.demand[row, g.cat["store"], ONSET:ONSET + T] = x
            else:
                lag = LAGS[g.cat["lag"]] if "lag" in g.cat else torch.zeros(k, dtype=torch.long)
                sc.loss[row[:, None], ONSET + lag[:, None] + torch.arange(T)] = x
        start = ONSET + OFFSETS[g.cat["offset"]]
        for i in range(DROP_LEN):
            sc.drop[row, g.cat["store"], start + i] = True
        return sc


# ---------- budget meter and objective ----------

class Evaluator:
    """Interaction I = S(D+M) - S(D) - S(M) + S(0) in shortage penalty, on shared paths.

    One unit of budget is one policy rollout on one path. Every arm is charged. The clean arm
    and repeated message-only arms are simulated once, cached and charged once.
    """

    def __init__(self, space, bank, policy=None, budget=float("inf")):
        self.space, self.bank, self.policy, self.budget = space, bank, policy or Policy(), budget
        self.used, self.messages = 0, {}
        self.clean = self._run(nothing(1, bank.stores))[0]

    def _run(self, sc):
        self.used += len(sc) * self.bank.paths
        return rollout(self.bank, self.policy, sc, check=False)[0][:, :, 1]

    def cost_of_next(self, n):
        return n * 3 * self.bank.paths     # upper bound: assumes no cached message arm

    def __call__(self, g, detail=False):
        sc = self.space.build(g)
        keys = list(zip(g.cat["store"].tolist(), g.cat["offset"].tolist()))
        new = [i for i, k in enumerate(keys) if k not in self.messages and k not in keys[:i]]
        if new:
            for i, r in zip(new, self._run(sc.only(shock=False).pick(new))):
                self.messages[keys[i]] = r
        both, shock = self._run(sc), self._run(sc.only(messages=False))
        alone = torch.stack([self.messages[k] for k in keys])
        value = both - shock - alone + self.clean
        return (value, both - self.clean) if detail else value.mean(1)


# ---------- optimisers ----------

def prior_excess(u):
    """Squared norm beyond the sqrt(d) shell, per dimension (Fontaine & Nikolaidis 2021, p.10)."""
    d = u.shape[1]
    return ((u ** 2).sum(1) - d).clamp_min(0) / d


def random_search(space, ev, gen, pop=40, **_):
    g, s = None, None
    while ev.used + ev.cost_of_next(pop) <= ev.budget:
        new = space.sample(pop, gen)
        v = ev(new)
        g, s = (new, v) if g is None else (Genome.join(g, new), torch.cat([s, v]))
    return g, s


def cem(space, ev, gen, pop=40, elite=8, smooth=0.8, penalty=0.0, floor=0.25, **_):
    """Cross-entropy method; elite share and smoothing within O'Kelly et al. 2018 (p.9)."""
    mean, std = torch.zeros(space.dim), torch.ones(space.dim)
    probs = {k: v.clone() for k, v in space.prior.items()}
    g, s = None, None
    while ev.used + ev.cost_of_next(pop) <= ev.budget:
        new = space.sample(pop, gen, mean, std, probs)
        v = ev(new)
        g, s = (new, v) if g is None else (Genome.join(g, new), torch.cat([s, v]))
        best = new.pick((v - penalty * prior_excess(new.u)).topk(elite).indices)
        mean = smooth * best.u.mean(0) + (1 - smooth) * mean
        std = (smooth * best.u.std(0) + (1 - smooth) * std).clamp_min(floor)
        for k, p in probs.items():
            freq = torch.bincount(best.cat[k], minlength=len(p)).float() / elite
            probs[k] = smooth * freq + (1 - smooth) * p + 0.05 * space.prior[k]
            probs[k] /= probs[k].sum()
    return g, s


def surrogate_search(space, ev, gen, pop=40, pool=2000, **_):
    """Rank many cheap prior samples with a ridge surrogate, simulate only the best
    (the loop of DiffTilt, Khandait et al. 2026, Alg. 1, with the GAN as the prior)."""
    def features(g):
        hot = [torch.nn.functional.one_hot(v, len(space.prior[k])).float() for k, v in g.cat.items()]
        x = torch.cat(hot + [s / s.sum(1, keepdim=True) * 4 for s in space.shapes(g)], 1)
        return torch.cos(x @ weight[:x.shape[1]] + phase) * (2 / 400) ** 0.5

    weight = 0.7 * torch.randn(200, 400, generator=gen)
    phase = 6.2832 * torch.rand(400, generator=gen)
    g = space.sample(pop, gen)
    s = ev(g)
    while ev.used + ev.cost_of_next(pop) <= ev.budget:
        f, centre = features(g), s.mean()
        fit = torch.linalg.solve(f.T @ f + 0.05 * torch.eye(400), f.T @ (s - centre))
        many = space.sample(pool, gen)
        keep = (features(many) @ fit).topk(pop - 10).indices
        new = Genome.join(many.pick(keep), space.sample(10, gen))     # keep some exploration
        v = ev(new)
        g, s = Genome.join(g, new), torch.cat([s, v])
    return g, s


def distinct(space, g, score, limit=5, similar=0.9):
    """Greedy top set, skipping near-duplicate stress maps (0.9 rule from the LLM branch)."""
    sc = space.build(g)
    maps = torch.cat([sc.demand.flatten(1) / SURGE_CAP, sc.loss, sc.drop.float().flatten(1)], 1)
    maps = torch.nn.functional.normalize(maps - maps.mean(1, keepdim=True), dim=1)
    chosen = []
    for i in score.argsort(descending=True).tolist():
        if all((maps[i] @ maps[j]) < similar for j in chosen):
            chosen.append(i)
        if len(chosen) == limit:
            break
    return chosen
