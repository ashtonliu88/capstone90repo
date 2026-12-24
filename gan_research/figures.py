"""Draw the figures in RESULTS.md from results/*.csv and the saved models: python figures.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from run import OUT, load_model, splits  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})
NAMES = {"free_random": "Free shapes, random", "free_cem": "Free shapes, CEM", "parametric_cem": "Decay curve, CEM",
         "resample_random": "Real incidents, random", "resample_surrogate": "Real incidents, surrogate",
         "log_gaussian_cem": "Log-Gaussian, CEM", "vae_cem": "VAE, CEM", "gan_random": "GAN, random",
         "gan_cem": "GAN, CEM", "gan_cem_prior": "GAN, CEM + prior penalty", "gan_surrogate": "GAN, surrogate"}
SOURCES = {"jitter": "Jittered real incidents", "log_gaussian": "Log-Gaussian", "vae": "VAE", "gan": "GAN",
           "parametric": "Decay curve", "free": "Free shapes"}
TYPES = {"surge": "Demand surge", "slump": "Demand slump", "capacity_loss": "Capacity loss"}
TASKS = {"surge": "Surge + lost requests", "capacity": "Capacity loss + lost requests", "compound": "All three"}


def legend(fig, labels):
    marks = [plt.Line2D([], [], color=c, ms=7, **(dict(lw=1) if c == MUTED else dict(marker="o", ls=""))) for c in labels]
    fig.legend(marks, list(labels.values()), loc="outside upper left", ncol=len(labels))


def shapes():
    test, gan = splits()[2], load_model("gan", 0)
    gen = torch.Generator().manual_seed(5)
    fig, ax = plt.subplots(2, 3, figsize=(9, 4.6), sharex=True, sharey="col", layout="constrained")
    for k, name in enumerate(TYPES.values()):
        r = test.pick((test.type == k).numpy())
        fake = gan(torch.randn(len(r), gan.dim, generator=gen), k, r.area, r.duration)
        for row, (x, colour) in enumerate(((r.shape, BLUE), (fake, ORANGE))):
            for y, d in zip(x * r.duration[:, None], r.duration.tolist()):
                ax[row, k].plot(range(1, d + 1), y[:d], color=colour, lw=1, alpha=0.35)
        ax[0, k].set_title(f"{name} (n = {len(r)})")
        ax[1, k].set_xlabel("Days since onset" if k == 2 else "Weeks since onset")
    ax[0, 0].set_ylabel("Real, held out\nheight / event mean")
    ax[1, 0].set_ylabel("GAN, same conditions\nheight / event mean")
    fig.savefig(OUT / "shapes.png")


def training():
    log = pd.read_csv(OUT / "training_log.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), layout="constrained")
    mean = log.groupby("step").mean(numeric_only=True)
    smooth = mean.rolling(3, center=True, min_periods=1).mean()
    for col, colour, text in (("critic_gap", BLUE, "Training incidents"), ("heldout_gap", ORANGE, "Held-out incidents")):
        ax[0].plot(smooth.index, smooth[col], color=colour, lw=2, label=text)
    ax[0].set(title="Critic gap, mean of 5 seeds", xlabel="Generator steps", ylim=(0, 0.15))
    ax[0].legend(loc="upper right", ncol=2)
    for _, one in log.groupby("seed"):
        ax[1].plot(one.step, one.val_w1, color=BLUE, lw=1.2, alpha=0.6)
    ax[1].set(title="Error on validation incidents, each seed", xlabel="Generator steps", ylabel="Normalised W1")
    ax[1].set_ylim(0, None)
    fig.savefig(OUT / "training.png")


def realism():
    t = pd.read_csv(OUT / "realism.csv").set_index(["source", "type"])
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True, layout="constrained")
    for a, (kind, title) in zip(ax, TYPES.items()):
        for y, s in enumerate(reversed(SOURCES)):
            a.plot(t.w1_mean[s, kind], y, "o", ms=8, color=ORANGE if s == "gan" else BLUE)
        a.axvline(t.w1_mean["real_training", kind], color=MUTED, lw=1)
        a.set(title=title, yticks=range(len(SOURCES)), yticklabels=list(reversed(SOURCES.values())), xlabel="Normalised W1")
        a.set_xlim(0, None)
        a.grid(axis="y", visible=False)
    legend(fig, {ORANGE: "GAN", BLUE: "Baselines", MUTED: "Real training incidents (line)"})
    fig.savefig(OUT / "realism.png")


def search():
    t = pd.read_csv(OUT / "search_summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.4), sharey=True, layout="constrained")
    for a, (task, title) in zip(ax, TASKS.items()):
        s = t[t.task == task].set_index("method")
        for y, m in enumerate(reversed(NAMES)):
            colour = ORANGE if m.startswith("gan") else BLUE
            a.plot([s.lo95[m], s.hi95[m]], [y, y], color=colour, lw=2)
            a.plot(s.iqm[m], y, "o", ms=7, color=colour)
        a.set(title=title, yticks=range(len(NAMES)), yticklabels=list(reversed(NAMES.values())), xlabel="Interaction score")
        a.grid(axis="y", visible=False)
    legend(fig, {ORANGE: "GAN shapes", BLUE: "Other shapes"})
    fig.savefig(OUT / "search.png")


def repair():
    """Strongest failure a new search finds after each repair, at four times the budget."""
    names = {"start": "Tuned policy, no repair", "mean_rule": "Mean-demand rule", "gan_guided": "Repaired on failures"}
    fresh = pd.read_csv(OUT / "reattack_summary.csv")
    fresh = fresh[fresh.budget == fresh.budget.max()]
    fig, ax = plt.subplots(1, 3, figsize=(9, 1.9), sharey=True, layout="constrained")
    for a, (task, title) in zip(ax, TASKS.items()):
        s = fresh[fresh.task == task].set_index("policy").worst_interaction
        for y, n in enumerate(reversed(names)):
            a.plot([0, s[n]], [y, y], color=GRID, lw=2)
            a.plot(s[n], y, "o", ms=8, color=BLUE)
            a.annotate(f"{s[n]:.0f}", (s[n], y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
        a.set(title=title, yticks=range(len(names)), yticklabels=list(reversed(names.values())),
              xlabel="Interaction after a fresh attack")
        a.set_xlim(0, fresh.worst_interaction.max() * 1.15)
        a.set_ylim(-0.6, len(names) - 0.4)
        a.grid(axis="y", visible=False)
    fig.savefig(OUT / "repair.png")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for draw in (shapes, training, realism, search, repair):
        draw()
        print(draw.__name__)
