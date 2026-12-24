"""Real disruption-and-recovery profiles from Favorita sales and port calls.

Every profile starts at onset and stops when the series is back near its baseline
(milestones after Poulin & Kane 2021; loss area after Bruneau et al. 2003).
Types: 0 demand surge, 1 demand slump (weekly store-family sales), 2 capacity loss
(daily port calls around tropical cyclones, rule of Joo, Cheon & Lee 2026).
Extracted profiles are cached in gan_research/data/, which git ignores: the Kaggle rules
forbid redistributing Favorita data. See LITERATURE.md [D1]-[D3].
"""
import hashlib
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).resolve().parents[1] / "data"
FAVORITA = ROOT / "baselinesimulation" / "data_files" / "favorita"
JOO = ("https://raw.githubusercontent.com/HanseonJoo/How-LLM-Ordering-Agents-Respond-to-Imperfect-"
       "Typhoon-Warnings-in-a-Multi-Echelon-Supply-Chain/63072b68b4f657b420f4b1d55568662b1eb61082/data/")
JOO_SHA = {"global_pairs.csv": "05a3d920", "global_portcalls.csv": "38ee9255"}

T = 16                                    # profile length in periods
TYPES = ("surge", "slump", "capacity_loss")
HELD_OUT_STORES = (3, 8, 9, 14, 17, 18, 23, 25, 28, 38, 45)
QUAKE = 171                               # week of 12 April 2016
WEEKS = 240


@dataclass
class Profiles:
    """shape [N,T] sums to 1 over the first `duration` steps; area is the loss or excess in
    multiples of one normal period; group identifies the shared shock (onset week or storm)."""
    shape: torch.Tensor
    area: torch.Tensor
    duration: torch.Tensor
    type: torch.Tensor
    group: np.ndarray
    split: np.ndarray

    def __len__(self):
        return len(self.shape)

    def pick(self, mask):
        i = np.where(mask)[0] if getattr(mask, "dtype", None) == bool else np.asarray(mask)
        return Profiles(self.shape[i], self.area[i], self.duration[i], self.type[i],
                        self.group[i], self.split[i])

    def part(self, *names):
        return self.pick(np.isin(self.split, names))


# ---------- demand: store-family weekly sales ----------

def _week_of(dates, day):
    day = np.datetime64(day)
    return int(np.where((dates <= day) & (dates + np.timedelta64(6, "D") >= day))[0][0])


def _calendar(dates):
    """Design matrix for payday, Christmas, Carnival and Good Friday, plus a Christmas guard."""
    xmas = [_week_of(dates, f"{y}-12-25") for y in (2013, 2014, 2015, 2016)]
    carnival = [_week_of(dates, d) for d in ("2013-02-12", "2014-03-04", "2015-02-17", "2016-02-09", "2017-02-28")]
    friday = [_week_of(dates, d) for d in ("2013-03-29", "2014-04-18", "2015-04-03", "2016-03-25", "2017-04-14")]
    dom = np.array([[int(str(d + np.timedelta64(k, "D"))[8:]) for k in range(7)] for d in dates])
    cols = [np.ones(WEEKS), ((dom <= 3) | (dom >= 30)).sum(1) / 5, ((dom >= 15) & (dom <= 18)).sum(1) / 4]
    for weeks, lags in ((xmas, range(-4, 5)), (carnival, range(-1, 2)), (friday, range(-1, 2))):
        for lag in lags:
            z = np.zeros(WEEKS)
            z[[w + lag for w in weeks if 0 <= w + lag < WEEKS]] = 1
            cols.append(z)
    guard = np.zeros(WEEKS, bool)
    guard[:3] = True
    for w in xmas:
        guard[w - 4:w + 4] = True
    return np.stack(cols, 1), guard


def _robust_fit(y, x):
    w = np.ones(len(y))
    for _ in range(30):
        b = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
        e = y - x @ b
        s = 1.4826 * np.median(abs(e)) + 1e-6
        w = np.sqrt(np.minimum(1, 1.5 * s / np.maximum(abs(e), 1e-9)))
    return b


def demand_events(kz=2.5, amin=0.20, min_duration=3, breadth=0.5):
    """Frozen detection rule. Returns one dict per recovered store-family event."""
    items = torch.load(FAVORITA / "weekly_sales.pt", map_location="cpu", weights_only=True)
    items = np.clip(items.numpy().squeeze(1).astype(float), 0, None)
    dates = pd.read_csv(FAVORITA / "dates_with_info.csv", parse_dates=["date"]).date.values[:WEEKS].astype("datetime64[D]")
    info = pd.read_csv(FAVORITA / "tensor_row_info.csv")
    rows = {k: np.asarray(v) for k, v in info.groupby(["store_nbr", "family"]).indices.items()}
    total = pd.DataFrame(items).groupby(info.store_nbr.values).sum()
    closed = {}
    for store, sales in total.iterrows():
        shut = np.zeros(WEEKS, bool)
        for t in range(12, WEEKS):
            if sales[t] < 0.25 * np.median(sales[:104]):
                shut[max(0, t - 1):t + 2] = True
        closed[store] = shut
    keys = [k for k, r in rows.items() if len(r) >= 5 and np.median(items[r].sum(0)[:104]) >= 100]
    train_count = pd.Series([f for s, f in keys if s not in HELD_OUT_STORES]).value_counts()
    keys = [k for k in keys if train_count.get(k[1], 0) >= 8]
    y = np.stack([items[rows[k]].sum(0) for k in keys])
    store, family = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    shut, training = np.stack([closed[s] for s in store]), ~np.isin(store, HELD_OUT_STORES)

    # Residual = log ratio to the trailing 12-week median, minus calendar and chain-wide effects.
    base = np.full(y.shape, np.nan)
    for t in range(12, WEEKS):
        base[:, t] = np.median(y[:, t - 12:t], 1)
    ratio = np.log((y + 1) / (base + 1))
    x, guard = _calendar(dates)
    fit = np.arange(12, 120)
    calendar, chain = np.zeros_like(ratio), np.zeros_like(ratio)
    for f in np.unique(family):
        i = family == f
        calendar[i] = x @ _robust_fit(np.median(ratio[i & training][:, fit], 0), x[fit])
    resid = ratio - calendar
    for f in np.unique(family):
        peers = np.where((family == f) & training)[0]
        for i in np.where(family == f)[0]:
            other = peers[peers != i]
            if len(other) >= 8:
                with warnings.catch_warnings():      # weeks 0-11 have no baseline yet
                    warnings.simplefilter("ignore", RuntimeWarning)
                    chain[i] = np.nanmedian(np.where(shut[other], np.nan, resid[other]), 0)
    resid = resid - chain
    scale = 1.4826 * np.nanmedian(abs(np.where(shut, np.nan, resid)[:, fit]), 1)

    events = []
    for i, key in enumerate(keys):
        start, near = max(np.log(1 + amin), kz * scale[i]), max(np.log(1.10), 1.5 * scale[i])
        t = 26
        while t < WEEKS - 2:
            if shut[i, max(0, t - 12):t + 1].any() or guard[t] or not abs(resid[i, t]) >= start:
                t += 1
                continue
            sign, path, calm, end = np.sign(resid[i, t]), [], 0, None
            for k in range(min(T + 2, WEEKS - t)):          # baseline frozen at onset
                path.append(np.log((y[i, t + k] + 1) / (base[i, t] + 1)) - calendar[i, t + k] - chain[i, t + k])
                calm = calm + 1 if sign * path[-1] < near else 0
                if calm == 2:
                    end = k - 1
                    break
            duration = max(end, 1) if end is not None else len(path)
            path = np.array(path[:duration])
            peak = int(np.argmax(sign * path))
            window = items[rows[key]]
            usual = np.median(window[:, t - 12:t], 1)
            moved = window[usual >= 3][:, t + peak] / usual[usual >= 3]
            share = np.mean(moved > 1.1) if sign > 0 else np.mean(moved < 0.9)
            if (end is not None and duration >= min_duration and share >= breadth
                    and not shut[i, t:min(WEEKS, t + duration + 1)].any()):
                events.append(dict(store=key[0], family=key[1], t=t, sign=int(sign), duration=duration,
                                   path=np.clip(sign * (np.exp(path) - 1), 0, None)))
            t += duration + 2
    return events


def _demand_split(e):
    end, held = e["t"] + e["duration"], e["store"] in HELD_OUT_STORES
    if held:
        return "test_store" if QUAKE <= e["t"] < 224 and end <= WEEKS else "unused"
    if 26 <= e["t"] < 104 and end <= 120:
        return "train"
    if 120 <= e["t"] < 142 and end <= 154:
        return "val"
    return "test_time" if QUAKE <= e["t"] < 224 and end <= WEEKS else "unused"


# ---------- supply: daily port calls ----------

def fetch_ports():
    folder = CACHE / "joo_ports"
    folder.mkdir(parents=True, exist_ok=True)
    for name, sha in JOO_SHA.items():
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(JOO + name, timeout=120) as r:
                path.write_bytes(r.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith(sha):
            path.unlink()
            raise RuntimeError(f"{name}: checksum {digest[:8]} does not match pinned {sha}")
    return folder


def port_events(min_calls=10):
    """Closure rule of Joo et al.; recovery ends on the first of two days at >= 90% of baseline."""
    folder = fetch_ports()
    pairs = pd.read_csv(folder / "global_pairs.csv", keep_default_na=False, na_values=[""])
    calls = pd.read_csv(folder / "global_portcalls.csv", parse_dates=["date"])
    pairs["t0"] = pd.to_datetime(pairs.t_ms, unit="ms").dt.normalize()
    day, events = pd.Timedelta(days=1), []
    for port, g in calls.groupby("port"):
        near = pairs[pairs.port == port]
        if near.empty:
            continue
        s = g.set_index("date").portcalls.sort_index().asfreq("D", fill_value=0).astype(float)
        base = s.shift(8).rolling(28, min_periods=20).median()
        ratio = (s / base).clip(upper=3)
        low = ratio.rolling(5, center=True).min()
        stormy = pd.Series(False, index=s.index)
        for t in near.t0:
            stormy.loc[t - 14 * day:t + 14 * day] = True
        calm = low[~stormy & (base >= 3)].dropna()
        if len(calm) <= 200:
            continue
        q05 = calm.quantile(0.05)
        if q05 <= 0 or ((calm < q05) & (calm <= 0.5)).mean() > 0.06:
            continue
        cut, seen = max(0.5, q05), set()
        for e in near.itertuples():
            if e.t0 not in base.index or not base[e.t0] >= min_calls or not (low[e.t0] < q05 and low[e.t0] <= 0.5):
                continue
            a = ratio.loc[e.t0 - 2 * day:e.t0 + 2 * day].idxmin()
            while ratio.get(a - day, 9) <= cut:
                a -= day
            loss = 1 - s.loc[a:a + (T + 1) * day].values / base[e.t0]
            if a in seen or len(loss) < T + 2:
                continue
            seen.add(a)
            back = np.where((loss[1:-1] <= 0.1) & (loss[2:] <= 0.1))[0]
            if len(back):                                  # otherwise not recovered inside T days
                d = int(back[0]) + 1
                events.append(dict(storm=e.sid, port=port, year=a.year, duration=d,
                                   path=np.clip(loss[:d], 0, 1)))
    return events


def load(refresh=False):
    """All profiles with leakage-safe splits: calendar time and store, or storm year."""
    cache = CACHE / "profiles.pt"
    if cache.exists() and not refresh:
        return Profiles(**torch.load(cache, weights_only=False))
    recs = [(e["path"], 0 if e["sign"] > 0 else 1, f"week{e['t']}", _demand_split(e)) for e in demand_events()]
    recs += [(e["path"], 2, e["storm"], "train" if e["year"] <= 2022 else "val" if e["year"] == 2023 else "test_time")
             for e in port_events()]
    path = np.zeros((len(recs), T))
    for row, r in zip(path, recs):
        row[:len(r[0])] = r[0]
    area = path.sum(1)
    out = dict(shape=torch.tensor(path / area[:, None], dtype=torch.float), area=torch.tensor(area, dtype=torch.float),
               duration=torch.tensor([len(r[0]) for r in recs]), type=torch.tensor([r[1] for r in recs]),
               group=np.array([r[2] for r in recs]), split=np.array([r[3] for r in recs]))
    CACHE.mkdir(exist_ok=True)
    torch.save(out, cache)
    return Profiles(**out)


def summary(p):
    rows = [dict(type=TYPES[k], split=s, incidents=int(m.sum()), independent_groups=len(set(p.group[m])),
                 median_duration=float(p.duration[m].float().median()), median_area=float(p.area[m].median()))
            for k in range(3) for s in ("train", "val", "test_time", "test_store")
            if (m := (p.type.numpy() == k) & (p.split == s)).any()]
    return pd.DataFrame(rows)
