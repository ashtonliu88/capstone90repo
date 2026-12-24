"""Small-sample realism checks. Every number is read against a real-vs-real noise floor.

Marginals and autocorrelation: Chen et al. 2018 (Fig. 4-5). Per-curve milestones, never the
mean curve: Poulin & Kane 2021. MMD with a permutation test: Gretton-style kernel test as used
by Khakifirooz & Fathi 2026 (Table 3). Real-vs-real floor: Cont et al. 2025 (Table 1).
Density/coverage: Naeem et al. 2020. Copying: Meehan et al. 2020.
"""
import torch

from .data import T


def curve_stats(shape, duration):
    """Per-curve summaries of a unit-area profile."""
    t = torch.arange(T).float()
    d = duration.float()
    centre = (shape * t).sum(1)
    return torch.stack([
        shape.argmax(1) / (d - 1).clamp_min(1),               # relative time of the peak
        shape.max(1).values * d,                               # peak over mean height
        centre / (d - 1).clamp_min(1),                         # relative centre of loss
        (shape[:, 1:] - shape[:, :-1]).abs().sum(1),           # roughness
        lag1(shape, duration)], 1)


STATS = ("peak_time", "peak_height", "centre", "roughness", "lag1_autocorr")


def lag1(shape, duration):
    m = (torch.arange(T)[None] < duration[:, None]).float()
    x = (shape - shape.sum(1, keepdim=True) / duration[:, None]) * m
    return (x[:, 1:] * x[:, :-1]).sum(1) / (x ** 2).sum(1).clamp_min(1e-9)


def wasserstein1(a, b):
    """1-D distance between two samples of any sizes, by quantile matching."""
    q = (torch.arange(200) + 0.5) / 200
    return (torch.quantile(a, q) - torch.quantile(b, q)).abs().mean()


def scaled(shape, duration):
    """Height relative to the event's own mean, so long and short events are comparable."""
    return shape * duration[:, None] / 4


def mmd2(k, n):
    """Unbiased squared MMD from a joint kernel matrix whose first n rows are sample one."""
    a, b, c = k[:n, :n], k[n:, n:], k[:n, n:]
    m = len(b)
    return ((a.sum() - a.trace()) / (n * (n - 1)) + (b.sum() - b.trace()) / (m * (m - 1)) - 2 * c.mean())


def mmd_test(x, y, gen, permutations=500):
    """Returns squared MMD and a permutation p value for 'same distribution'."""
    z = torch.cat([x, y])
    d = torch.cdist(z, z) ** 2
    scale = d[d > 0].median()
    k = sum(torch.exp(-d / (s * scale)) for s in (0.25, 1.0, 4.0))
    n, value = len(x), None
    value = mmd2(k, n)
    null = torch.stack([mmd2(k[p][:, p], n) for p in
                        (torch.randperm(len(z), generator=gen) for _ in range(permutations))])
    return value.item(), ((null >= value).sum().item() + 1) / (permutations + 1)


def nearest(x, ref, skip_self=False):
    d = torch.cdist(x, ref)
    if skip_self:
        d.fill_diagonal_(float("inf"))
    return d.min(1).values


def oddness(shape, duration, ref):
    """Percentile of a profile's distance to its nearest real training profile, relative to
    leave-one-out distances among the real profiles. 50 is typical, 100 is unlike anything seen."""
    r = scaled(ref.shape, ref.duration)
    real = nearest(r, r, skip_self=True)
    return 100 * (nearest(scaled(shape, duration), r)[:, None] > real[None]).float().mean(1)


def coverage(fake, real, k=5):
    """Density and coverage of Naeem et al. 2020 (Eq. 4-5). Use equal sample sizes."""
    radius = torch.cdist(real, real).fill_diagonal_(float("inf")).topk(k, largest=False).values[:, -1]
    inside = torch.cdist(real, fake) < radius[:, None]
    return (inside.sum() / (k * len(fake))).item(), inside.any(1).float().mean().item()


def copying(fake, held_out, train):
    """Data-copying check of Meehan et al. 2020: P(fake is closer to training data than a held-out
    real profile is). 0.5 is ideal, near 1 means memorised."""
    a, b = nearest(fake, train), nearest(held_out, train)
    return ((a[:, None] < b[None]).float() + 0.5 * (a[:, None] == b[None]).float()).mean().item()


def compare(fake_shape, duration, real, train, gen, permutations=500):
    """All checks for one incident type. fake_shape uses the durations given."""
    f, r = scaled(fake_shape, duration), scaled(real.shape, real.duration)
    sf, sr = curve_stats(fake_shape, duration), curve_stats(real.shape, real.duration)
    spread = curve_stats(train.shape, train.duration).std(0).clamp_min(1e-6)
    gaps = torch.stack([wasserstein1(sf[:, j], sr[:, j]) / spread[j] for j in range(len(STATS))])
    out = {f"w1_{n}": g.item() for n, g in zip(STATS, gaps)}
    out["w1_mean"] = gaps.mean().item()
    if permutations:
        out["mmd2"], out["mmd_p"] = mmd_test(f, r, gen, permutations)
        out["density"], out["coverage"] = coverage(f[:len(r)], r)
        out["copying"] = copying(f, r, scaled(train.shape, train.duration))
    out["spread_ratio"] = (torch.pdist(f).mean() / torch.pdist(r).mean()).item()
    return out
