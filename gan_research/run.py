"""Reproduce every result: python run.py [tune train realism search repair | all]

Stages read earlier outputs from data/ (models, git-ignored) and write results/ (tracked).
Jobs run as separate single-threaded processes, so results do not depend on core count.
"""
import csv
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ganstress import data, gan, realism, repair, search  # noqa: E402
from ganstress.replay import Bank, Policy, make_bank, nothing, rollout  # noqa: E402

OUT, MODELS = HERE / "results", HERE / "data" / "models"
WORKERS, GAN_SEEDS = 8, 5


def one_thread():
    torch.set_num_threads(1)


def parallel(fn, jobs):
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"), initializer=one_thread) as pool:
        return list(pool.map(fn, jobs))


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def splits():
    p = data.load()
    return p.part("train"), p.part("val"), p.part("test_time", "test_store")


# ---------- 1. choose critic, packing and learning rate on validation incidents ----------

def tune_job(job):
    critic, pac, lr, seed = job
    train, val, _ = splits()
    t = time.time()
    _, _, info = gan.train_gan(train, val, gan.Config(critic=critic, pac=pac, lr=lr, seed=seed))
    return dict(critic=critic, pac=pac, lr=lr, seed=seed, **info, seconds=time.time() - t)


def tune():
    rows = parallel(tune_job, list(itertools.product(("conv", "mlp"), (1, 4), (1e-4, 5e-4), range(3))))
    write("tuning.csv", rows)
    cells = {}
    for r in rows:
        cells.setdefault((r["critic"], r["pac"], r["lr"]), []).append(r["val_w1"])
    for k, v in sorted(cells.items(), key=lambda kv: sum(kv[1])):
        print(k, "val W1 mean %.3f" % (sum(v) / len(v)), [round(x, 3) for x in v])
    best = min(cells, key=lambda k: sum(cells[k]))
    (OUT / "chosen_config.json").write_text(json.dumps(dict(zip(("critic", "pac", "lr"), best))) + "\n")


# ---------- 2. train the chosen GAN and the VAE baseline over several seeds ----------

def train_job(job):
    kind, seed = job
    train, val, _ = splits()
    MODELS.mkdir(parents=True, exist_ok=True)
    if kind == "vae":
        model, info = gan.train_vae(train, val, seed)
        log = []
    else:
        cfg = json.loads((OUT / "chosen_config.json").read_text())
        model, log, info = gan.train_gan(train, val, gan.Config(seed=100 + seed, **cfg))
    torch.save(dict(net=model.net.state_dict(), edges=model.edges), MODELS / f"{kind}{seed}.pt")
    return [dict(seed=seed, **r) for r in log], dict(model=kind, seed=seed, **info)


def load_model(kind, seed):
    saved = torch.load(MODELS / f"{kind}{seed}.pt", weights_only=True)
    net = gan.Generator()
    net.load_state_dict(saved["net"])
    return gan.Trained(net, saved["edges"])


def train():
    done = parallel(train_job, list(itertools.product(("gan", "vae"), range(GAN_SEEDS))))
    write("training_log.csv", [r for log, _ in done for r in log])
    write("training_summary.csv", [info for _, info in done])
    for _, info in done:
        print(info)


# ---------- 3. realism on held-out incidents ----------

def make_source(name, seed=0):
    train = splits()[0]
    if name in ("gan", "vae"):
        return load_model(name, seed % GAN_SEEDS)
    return dict(free=search.Free, parametric=search.Parametric, resample=lambda: search.Resample(train),
                jitter=lambda: gan.Jitter(train), log_gaussian=lambda: gan.LogGaussian(train))[name]()


def downstream(shape, real, kind, seed):
    """Policy-loss check in the spirit of Tail-GAN: do generated and real incidents produce the
    same distribution of excess shortage under several policies? Relative W1, lower is better."""
    bank = make_bank(64, 40000)
    use = torch.where(real.duration >= 3)[0]
    g = torch.Generator().manual_seed(seed)
    store = torch.randint(5, (len(use),), generator=g)
    start = search.ONSET + search.OFFSETS[torch.randint(len(search.OFFSETS), (len(use),), generator=g)]
    row, out = torch.arange(len(use)), []
    budget = (search.SURGE_UNITS, search.SURGE_CAP) if kind == 0 else (search.LOSS_PERIODS, search.LOSS_CAP)
    for policy in (Policy(), Policy(fallback=1.0), Policy(z_store=2.0, z_wh=3.0)):
        clean, loss = rollout(bank, policy, nothing(1, 5), check=False)[0][0, :, 1].mean(), []
        for x in (shape[use], real.shape[use]):
            sc = nothing(len(use), 5)
            y = search.project(x, *budget)
            if kind == 0:
                sc.demand[row, store, search.ONSET:search.ONSET + data.T] = y
            else:
                sc.loss[:, search.ONSET:search.ONSET + data.T] = y
            for i in range(search.DROP_LEN):
                sc.drop[row, store, start + i] = True
            loss.append(rollout(bank, policy, sc, check=False)[0][:, :, 1].mean(1) - clean)
        out.append((realism.wasserstein1(*loss) / loss[1].mean()).item())
    return sum(out) / len(out)


def realism_job(job):
    name, seed = job
    train, _, test = splits()
    gen, rows = torch.Generator().manual_seed(1000 + seed), []
    source = None if name == "real_training" else make_source(name, seed)
    for kind in range(3):
        t, r = train.pick((train.type == kind).numpy()), test.pick((test.type == kind).numpy())
        n = len(r)
        for rep in range(10):
            if source is None:             # noise floor: other real incidents, same sample size
                j = torch.multinomial(torch.ones(len(t)), n, n > len(t), generator=gen)
                fake, dur = t.shape[j], t.duration[j]
            else:
                fake, dur = source(torch.randn(n, source.dim, generator=gen), kind, r.area, r.duration), r.duration
            m = realism.compare(fake, dur, r, t, gen, permutations=200)
            if kind != 1 and rep < 2:
                q = r if source is not None else data.Profiles(r.shape, r.area, torch.minimum(r.duration, dur), r.type, r.group, r.split)
                m["policy_loss_w1"] = downstream(fake, q, kind, rep)
            if source is not None and rep == 0:
                i = int((r.duration - r.duration.float().median()).abs().argmin())
                one = source(torch.randn(100, source.dim, generator=gen), kind, r.area[i].expand(100), r.duration[i].expand(100))
                m["fixed_condition_spread"] = (torch.pdist(realism.scaled(one, r.duration[i].expand(100))).mean()
                                               / torch.pdist(realism.scaled(r.shape, r.duration)).mean()).item()
            rows.append(dict(source=name, seed=seed, type=data.TYPES[kind], rep=rep, **m))
    return rows


def average(rows, keys, skip=("seed", "rep")):
    cells = {}
    for r in rows:
        cells.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in cells.items():
        row = dict(zip(keys, key))
        for c in dict.fromkeys(c for r in rs for c in r):
            v = [r[c] for r in rs if c in r and isinstance(r[c], (int, float))]
            if c not in keys + skip and v:
                row[c] = sum(v) / len(v)
        out.append(row)
    return out


def run_realism():
    jobs = [(n, s) for n in ("real_training", "jitter", "log_gaussian", "parametric", "free", "vae", "gan") for s in range(GAN_SEEDS)]
    rows = [r for rs in parallel(realism_job, jobs) for r in rs]
    for r in rows:
        r["mmd_reject"] = float(r.pop("mmd_p") < 0.05)
    table = average(rows, ("source", "type"))
    names = list(dict.fromkeys(k for r in table for k in r))
    write("realism.csv", [{k: r.get(k, "") for k in names} for r in table])
    for r in average(table, ("source",), ()):
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if not k.startswith("w1_p")})


# ---------- 4. equal-budget search for coordination failures ----------

BUDGET, SEARCH_PATHS, SEARCH_SEEDS = 20000, 32, 20
METHODS = {                                # name -> (shape source, optimiser, options)
    "free_random": ("free", "random_search", {}), "free_cem": ("free", "cem", {}),
    "parametric_cem": ("parametric", "cem", {}), "resample_random": ("resample", "random_search", {}),
    "resample_surrogate": ("resample", "surrogate_search", {}), "log_gaussian_cem": ("log_gaussian", "cem", {}),
    "vae_cem": ("vae", "cem", {}), "gan_random": ("gan", "random_search", {}), "gan_cem": ("gan", "cem", {}),
    "gan_cem_prior": ("gan", "cem", dict(penalty=10.0)), "gan_surrogate": ("gan", "surrogate_search", {})}


def paths(bank, seed, n=SEARCH_PATHS):
    i = torch.randperm(bank.paths, generator=torch.Generator().manual_seed(seed))[:n]
    return Bank({k: v[i] for k, v in bank.data.items()}, bank.problem, bank.obs_params, bank.mu, bank.sd)


def attack(method, task, seed, policy=None, budget=BUDGET):
    source, optimiser, options = METHODS[method]
    pool, train = make_bank(2048, 10000), splits()[0]
    space = search.Space(task, make_source(source, seed), train, pool.mu)
    ev = search.Evaluator(space, paths(pool, seed), policy, budget)
    g, score = getattr(search, optimiser)(space, ev, torch.Generator().manual_seed(7000 + seed), **options)
    return space, ev, g, score


def threshold_job(task):
    """Failure threshold: 95th percentile of random feasible schedules, fixed before any search."""
    pool, train = make_bank(256, 50000), splits()[0]
    space = search.Space(task, search.Free(), train, pool.mu)
    v = search.Evaluator(space, pool)(space.sample(600, torch.Generator().manual_seed(99)))
    return task, torch.quantile(v, 0.95).item()


@torch.no_grad()
def search_job(job):
    method, task, seed, limit = job
    space, ev, g, score = attack(method, task, seed)
    fresh = search.Evaluator(space, make_bank(1024, 20000))
    # best-so-far candidate at each budget checkpoint, always re-scored on fresh paths
    curve, n = {}, len(score)
    for share in (0.25, 0.5, 1.0):
        m = max(40, int(n * share))
        curve[share] = int(score[:m].argmax())
    top = search.distinct(space, g, score, limit=30)
    ids = torch.tensor(top + list(curve.values()))
    value, excess = fresh(g.pick(ids), detail=True)
    value, excess = value.mean(1), excess.mean(1)
    train, odd = splits()[0], []
    for j, (kind, x) in enumerate(zip(space.kinds, space.shapes(g.pick(ids[:5])))):
        ref = train.pick((train.type == kind).numpy())
        odd.append(realism.oddness(x / x.sum(1, keepdim=True), g.cat[f"duration{kind}"][ids[:5]], ref))
    odd = torch.stack(odd).mean(0)
    return dict(method=method, task=task, seed=seed, rollouts=ev.used, candidates=n,
                search_score=score.max().item(), interaction=value[0].item(), excess_shortage=excess[0].item(),
                top5_interaction=value[:5].mean().item(), distinct_failures=int((value[:len(top)] >= limit).sum()),
                failures_per_1000=1000 * (value[:len(top)] >= limit).sum().item() / ev.used,
                oddness_best=odd[0].item(), oddness_top5=odd.mean().item(),
                latent_norm2_per_dim=(g.u[ids[0]] ** 2).mean().item(),
                at_quarter=value[len(top)].item(), at_half=value[len(top) + 1].item())


def iqm(x):
    x = x.sort().values
    k = len(x) // 4
    return x[k:len(x) - k].mean()


def bootstrap(x, fn=iqm, n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.stack([fn(x[torch.randint(len(x), (len(x),), generator=g)]) for _ in range(n)])
    return torch.quantile(v, 0.025).item(), torch.quantile(v, 0.975).item()


def run_search():
    limits = dict(parallel(threshold_job, list(search.TASKS)))
    rows = parallel(search_job, [(m, t, s, limits[t]) for t in search.TASKS for m in METHODS for s in range(SEARCH_SEEDS)])
    write("search_runs.csv", rows)
    out = []
    for task in search.TASKS:
        pick = lambda m, c: torch.tensor([float(r[c]) for r in rows if r["task"] == task and r["method"] == m])
        for m in METHODS:
            x, lo_hi = pick(m, "interaction"), {}
            for ref in ("free_cem", "gan_random"):       # paired by seed: same search paths
                d = x - pick(ref, "interaction")
                lo, hi = bootstrap(d, torch.mean)
                lo_hi.update({f"minus_{ref}": d.mean().item(), f"lo_{ref}": lo, f"hi_{ref}": hi})
            lo, hi = bootstrap(x)
            out.append(dict(task=task, method=m, threshold=limits[task], iqm=iqm(x).item(), lo95=lo, hi95=hi, **lo_hi,
                            excess_shortage=pick(m, "excess_shortage").mean().item(),
                            distinct_failures=pick(m, "distinct_failures").mean().item(),
                            failures_per_1000=pick(m, "failures_per_1000").mean().item(),
                            oddness_top5=pick(m, "oddness_top5").mean().item(),
                            latent_norm2_per_dim=pick(m, "latent_norm2_per_dim").mean().item(),
                            iqm_quarter_budget=iqm(pick(m, "at_quarter")).item()))
    write("search_summary.csv", out)
    for r in out:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


# ---------- 5. repair, replay, fresh attack ----------

REPAIR_SETS = {"random_feasible": "free_random", "real_resampled": "resample_random",
               "free_cem": "free_cem", "gan_guided": "gan_cem"}
ATTACKERS, ATTACK_SEEDS = ("free_cem", "gan_cem", "resample_surrogate"), 10


@torch.no_grad()
def failures_job(job):
    """Top distinct failures of one attack on the start policy."""
    policy, method, task, seed = job
    space, _, g, score = attack(method, task, seed, policy)
    return space.build(g.pick(torch.tensor(search.distinct(space, g, score, limit=4))))


@torch.no_grad()
def repair_job(job):
    name, failures, start = job
    return name, repair.choose(make_bank(128, 60000), failures, start)


@torch.no_grad()
def reattack_job(job):
    policy, method, task, seed, budget = job
    space, ev, g, score = attack(method, task, 500 + seed, policy, budget)
    fresh = search.Evaluator(space, make_bank(1024, 20000), policy)
    value, excess = fresh(g.pick(score.argmax()[None]), detail=True)
    return dict(z_store=policy.z_store, z_wh=policy.z_wh, fallback=policy.fallback, attacker=method, task=task,
                seed=seed, budget=budget, interaction=value.mean().item(), excess_shortage=excess.mean().item())


@torch.no_grad()
def run_repair():
    start = repair.choose(make_bank(128, 60000))                 # lowest ordinary cost, no failures seen
    jobs = [(start, m, t, s) for m in REPAIR_SETS.values() for t in search.TASKS for s in range(6)]
    found = {j[1:]: f for j, f in zip(jobs, parallel(failures_job, jobs))}
    # seeds 0-2 repair, seeds 3-5 are held-out old failures
    sets = {n: repair.join([found[m, t, s] for t in search.TASKS for s in range(3)]) for n, m in REPAIR_SETS.items()}
    old = repair.join([found[m, t, s] for m in REPAIR_SETS.values() for t in search.TASKS for s in range(3, 6)])
    fixed = {"start": start, "mean_rule": Policy(start.z_store, start.z_wh, 1.0)}
    fixed.update(parallel(repair_job, [(n, f, start) for n, f in sets.items()]))
    test, rows = make_bank(512, 20000), []
    for name, p in fixed.items():
        ordinary, replay = repair.service(test, p, nothing(1, 5)), repair.service(test, p, old)
        rows.append(dict(policy=name, z_store=p.z_store, z_wh=p.z_wh, fallback=p.fallback,
                         **{f"ordinary_{k}": v for k, v in ordinary.items()}, **{f"replay_{k}": v for k, v in replay.items()},
                         replay_excess_shortage=replay["shortage"] - ordinary["shortage"]))
        print(rows[-1], flush=True)
    write("repair_policies.csv", rows)
    # identical policies are attacked once
    key = lambda p: (p.z_store, p.z_wh, p.fallback)
    unique = list({key(p): p for p in fixed.values()}.values())
    hits = parallel(reattack_job, [(p, a, t, s, b) for p in unique for b in (4 * BUDGET, BUDGET) for t in search.TASKS
                                   for a in ATTACKERS for s in range(ATTACK_SEEDS)])
    write("reattack_runs.csv", hits)

    def worst(p, task, budget, col):
        """Strongest attacker for each seed."""
        return torch.tensor([max(h[col] for h in hits if (h["z_store"], h["z_wh"], h["fallback"]) == key(p)
                                 and (h["task"], h["budget"], h["seed"]) == (task, budget, s)) for s in range(ATTACK_SEEDS)])
    out = []
    for n, p in fixed.items():
        for t in search.TASKS:
            for b in (BUDGET, 4 * BUDGET):
                row = dict(policy=n, task=t, budget=b)
                for col in ("interaction", "excess_shortage"):
                    x = worst(p, t, b, col)
                    cut = worst(start, t, b, col) - x
                    lo, hi = bootstrap(cut, torch.mean)
                    row.update({f"worst_{col}": x.mean().item(), f"{col}_cut": cut.mean().item(),
                                f"{col}_cut_lo": lo, f"{col}_cut_hi": hi})
                out.append(row)
    write("reattack_summary.csv", out)
    for r in out:
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})


STAGES = dict(tune=tune, train=train, realism=run_realism, search=run_search, repair=run_repair)

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    for stage in (STAGES if names == ["all"] else names):
        start = time.time()
        STAGES[stage]()
        print(f"[{stage}] {time.time() - start:.0f}s", flush=True)
