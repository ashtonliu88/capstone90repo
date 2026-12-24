"""Small conditional WGAN-GP for disruption-and-recovery shapes, and a VAE baseline.

Reference keys match LITERATURE.md.
  loss, two-sided penalty, Adam(0, 0.9), 5 critic steps   [G1] Gulrajani et al. 2017, Eq. 3, Alg. 1
  penalty on x only, same condition at both ends           [G3] Adler & Oktem 2018, Eq. 13
                                                           [G4] Xu et al. 2019 (CTGAN), Alg. 1
  condition concatenated in both networks                  [G5] Mirza & Osindero 2014, sec. 3.2
  one-hot incident type and severity class                 [A2] Chen et al. 2018
  shape separated from severity                            [G6] Lin et al. 2020 (DoppelGANger), sec. 4.2
  types drawn by log frequency                             [G4] sec. 4.3
  optional packing                                         [G7] Lin et al. 2018 (PacGAN), sec. 2
  averaged generator weights                               [G8] Yazici et al. 2019, Eq. 2
  held-out critic gap                                      [G1] sec. 5.6; [G9] Karras et al. 2020, Eq. 1
Masked softmax output, masked penalty and network sizes are our own choices.
"""
import copy
from dataclasses import dataclass

import torch
from torch import nn

from .data import T
from .realism import compare, scaled

BINS = 3                                   # coarse severity classes within each type
Z_DIM = 8


def mask_of(duration):
    return (torch.arange(T)[None] < duration[:, None]).float()


def severity_edges(train):
    """Type-specific severity tertiles, from training incidents only."""
    q = torch.arange(1, BINS) / BINS
    return torch.stack([torch.quantile(train.area[train.type == k], q) for k in range(3)])


def condition(kind, area, duration, edges):
    level = (area[:, None] > edges[kind]).sum(1)
    return torch.cat([nn.functional.one_hot(kind, 3).float(),
                      nn.functional.one_hot(level, BINS).float(), mask_of(duration)], 1)


C_DIM = 3 + BINS + T


class Generator(nn.Module):
    """(z, condition) -> non-negative shape that is zero after the event and sums to one."""

    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(Z_DIM + C_DIM, width), nn.LeakyReLU(0.2),
                                 nn.Linear(width, width), nn.LeakyReLU(0.2), nn.Linear(width, T))

    def forward(self, z, c):
        logits = self.net(torch.cat([z, c], 1))
        return torch.softmax(logits.masked_fill(c[:, -T:] == 0, -1e9), 1)


class Critic(nn.Module):
    """Scores pac profiles that share one condition. No batch norm ([G1] sec. 4)."""

    def __init__(self, kind="mlp", pac=1, width=64):
        super().__init__()
        self.kind, self.pac = kind, pac
        if kind == "conv":
            self.body = nn.Sequential(nn.Conv1d(pac + 1, 32, 3, padding=1), nn.LeakyReLU(0.2),
                                      nn.Conv1d(32, 32, 3, 2, 1), nn.LeakyReLU(0.2), nn.Flatten())
            size = 32 * T // 2
        else:
            self.body, size = nn.Flatten(), (pac + 1) * T
        self.head = nn.Sequential(nn.Linear(size + C_DIM, width), nn.LeakyReLU(0.2),
                                  nn.Linear(width, width), nn.LeakyReLU(0.2), nn.Linear(width, 1))

    def forward(self, x, c):
        """x [B, pac, T], c [B, C_DIM]"""
        return self.head(torch.cat([self.body(torch.cat([x, c[:, None, -T:]], 1)), c], 1)).squeeze(1)


def gradient_penalty(critic, real, fake, c, gen):
    eps = torch.rand(len(real), 1, 1, generator=gen)
    x = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(x, c).sum(), x, create_graph=True)
    grad = grad * c[:, None, -T:]          # cells after the event never vary, so ignore them
    norm = (grad.flatten(1).pow(2).sum(1) + 1e-12).sqrt()
    return ((norm - 1) ** 2).mean(), norm.mean()


@dataclass
class Config:
    critic: str = "mlp"
    pac: int = 1
    steps: int = 4000
    batch: int = 64
    n_critic: int = 5
    lr: float = 1e-4
    lam: float = 10.0
    ema: float = 0.999
    seed: int = 0


class Trained:
    """Frozen generator with the same call signature as the other shape sources."""
    dim = Z_DIM

    def __init__(self, net, edges):
        self.net, self.edges = net.eval(), edges

    @torch.no_grad()
    def __call__(self, u, kind, area, duration):
        kind = torch.full((len(u),), kind) if isinstance(kind, int) else kind
        return self.net(u, condition(kind, area, duration, self.edges))


def held_out_score(source, val, train, gen, repeats=4):
    """Mean normalised W1 over types on validation incidents, used to pick a checkpoint."""
    out = []
    for k in range(3):
        v, t = val.pick((val.type == k).numpy()), train.pick((train.type == k).numpy())
        n = len(v)
        c = torch.arange(n).repeat(repeats)
        fake = source(torch.randn(len(c), source.dim, generator=gen), v.type[c], v.area[c], v.duration[c])
        out.append(compare(fake, v.duration[c], v, t, gen, permutations=0)["w1_mean"])
    return sum(out) / 3


def train_gan(train, val, cfg, every=100):
    """Returns the best averaged generator on validation incidents and the real training log."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    edges = severity_edges(train)
    g, d = Generator(), Critic(cfg.critic, cfg.pac)
    avg = copy.deepcopy(g).requires_grad_(False)
    opt_g = torch.optim.Adam(g.parameters(), cfg.lr, betas=(0.0, 0.9))
    opt_d = torch.optim.Adam(d.parameters(), cfg.lr, betas=(0.0, 0.9))
    x_all = scaled(train.shape, train.duration)
    c_all = condition(train.type, train.area, train.duration, edges)
    c_val, x_val = condition(val.type, val.area, val.duration, edges), scaled(val.shape, val.duration)
    count = torch.bincount(train.type, minlength=3).float()
    weight = (count.log() / count)[train.type]          # log-frequency type sampling
    cells = [torch.where((c_all == c).all(1))[0] for c in c_all]

    def batch():
        i = torch.multinomial(weight, cfg.batch, True, generator=gen)
        if cfg.pac == 1:
            return x_all[i][:, None], c_all[i]
        mates = [cells[j][torch.randint(len(cells[j]), (cfg.pac,), generator=gen)] for j in i.tolist()]
        return x_all[torch.stack(mates)], c_all[i]

    def fake(net, c, pac):
        cc = c.repeat_interleave(pac, 0)
        x = net(torch.randn(len(cc), Z_DIM, generator=gen), cc)
        return scaled(x, cc[:, -T:].sum(1)).view(len(c), pac, T)

    log, best = [], (float("inf"), None, 0)
    for step in range(1, cfg.steps + 1):
        for _ in range(cfg.n_critic):
            real, c = batch()
            with torch.no_grad():
                f = fake(g, c, cfg.pac)
            gp, norm = gradient_penalty(d, real, f, c, gen)
            gap = d(real, c).mean() - d(f, c).mean()
            opt_d.zero_grad()
            (-gap + cfg.lam * gp).backward()
            opt_d.step()
        _, c = batch()
        opt_g.zero_grad()
        (-d(fake(g, c, cfg.pac), c).mean()).backward()
        opt_g.step()
        with torch.no_grad():
            for a, p in zip(avg.parameters(), g.parameters()):
                a.lerp_(p, 1 - cfg.ema)
            if step % every == 0:
                same = lambda x: x[:, None].expand(-1, cfg.pac, -1)
                v = (d(same(x_val), c_val).mean() - d(fake(g, c_val, cfg.pac), c_val).mean()).item()
                score = held_out_score(Trained(avg, edges), val, train, gen) if step >= 500 else float("nan")
                log.append(dict(step=step, critic_gap=gap.item(), heldout_gap=v, grad_norm=norm.item(), val_w1=score))
                if score < best[0]:
                    best = (score, copy.deepcopy(avg), step)
    return Trained(best[1], edges), log, dict(best_step=best[2], val_w1=best[0])


class VAE(nn.Module):
    """Conditional VAE with the GAN's generator as decoder. Baseline, after TimeVAE [G12]."""

    def __init__(self, width=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(T + C_DIM, width), nn.LeakyReLU(0.2), nn.Linear(width, 2 * Z_DIM))
        self.dec = Generator(width)


def train_vae(train, val, seed=0, steps=4000, batch=64, beta=0.02, every=100):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    edges, net = severity_edges(train), VAE()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    x_all, c_all = scaled(train.shape, train.duration), condition(train.type, train.area, train.duration, edges)
    count = torch.bincount(train.type, minlength=3).float()
    weight, best = (count.log() / count)[train.type], (float("inf"), None, 0)
    for step in range(1, steps + 1):
        i = torch.multinomial(weight, batch, True, generator=gen)
        x, c = x_all[i], c_all[i]
        mu, logvar = net.enc(torch.cat([x, c], 1)).chunk(2, 1)
        z = mu + (0.5 * logvar).exp() * torch.randn(mu.shape, generator=gen)
        out = scaled(net.dec(z, c), c[:, -T:].sum(1))
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)
        opt.zero_grad()
        (((out - x) ** 2).sum(1) + beta * kl).mean().backward()
        opt.step()
        if step % every == 0 and step >= 500:
            with torch.no_grad():
                score = held_out_score(Trained(net.dec, edges), val, train, gen)
            if score < best[0]:
                best = (score, copy.deepcopy(net.dec), step)
            net.dec.train()
    return Trained(best[1], edges), dict(best_step=best[2], val_w1=best[0])


# ---------- non-neural baselines for realism ----------

class Jitter:
    """Resample a real training profile of the same type and similar duration, with 10% noise."""
    dim = T + 1

    def __init__(self, train, noise=0.1):
        from .search import Resample
        self.pick, self.noise = Resample(train), noise

    def __call__(self, u, kind, area, duration):
        kinds = torch.full((len(u),), kind) if isinstance(kind, int) else kind
        x = torch.zeros(len(u), T)
        for k in kinds.unique():
            i = kinds == k
            x[i] = self.pick(u[i, :1], k, area[i], duration[i])
        x = x * (self.noise * u[:, 1:]).exp() * mask_of(duration)
        return x / x.sum(1, keepdim=True)


class LogGaussian:
    """Gaussian on log heights in relative time, per type: a copula-style linear baseline."""
    dim = 8

    def __init__(self, train):
        self.fit = {}
        for k in range(3):
            i = torch.where(train.type == k)[0]
            y = torch.stack([self._stretch(train.shape[j], int(train.duration[j]), 8) for j in i])
            y = (y + 0.05 * y.mean()).log()
            cov = torch.cov(y.T) + 1e-3 * torch.eye(8)
            self.fit[k] = (y.mean(0), torch.linalg.cholesky(cov))

    @staticmethod
    def _stretch(x, d, size):
        return nn.functional.interpolate(x[None, None, :d], size=size, mode="linear", align_corners=True)[0, 0]

    def __call__(self, u, kind, area, duration):
        kinds = [kind] * len(u) if isinstance(kind, int) else kind.tolist()
        out = torch.zeros(len(u), T)
        for n, (k, d) in enumerate(zip(kinds, duration.tolist())):
            m, l = self.fit[k]
            out[n, :d] = self._stretch((m + l @ u[n]).exp(), 8, d)
        return out / out.sum(1, keepdim=True)
