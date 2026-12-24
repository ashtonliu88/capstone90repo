# GAN prototype for coordination stress tests

A small conditional GAN learns what real disruptions look like as they hit and fade. A search then uses it to find disruptions that make our inventory policy fail because store requests go missing at the wrong time. We repair the policy on those failures and attack it again.

- [RESULTS.md](RESULTS.md): what happened, including where simple methods win
- [LITERATURE.md](LITERATURE.md): which part comes from which paper
- [references.bib](references.bib): citations for the report

## How it fits together

1. **Real incidents.** `data.py` cuts surges and slumps out of weekly Favorita sales, and capacity losses out of daily port calls around tropical cyclones.
2. **GAN.** `gan.py` learns the shape of an incident over time, given its type, severity class and duration.
3. **Realism.** `realism.py` compares generated shapes with incidents held out by date, store and storm.
4. **Search.** `search.py` looks for the shape, timing, store and duration that do the most damage. Every method gets the same shock size and the same number of simulator runs.
5. **Repair.** `repair.py` retunes the policy, freezes it and attacks it again.

`replay.py` runs each scenario through the original simulator in `../baselinesimulation`, which is unchanged. With unlimited supplier capacity it reproduces the pilot's published numbers exactly, and a test checks this.

**The score.** Each scenario runs four times on the same demand paths: with the shock and lost requests together, with each alone, and with neither. The interaction score is the extra shortage cost that appears only when both happen:

```text
I = S(both) − S(shock only) − S(lost requests only) + S(neither)
```

## Run it

From this folder, with the environment described in [`../experiments/README.md`](../experiments/README.md):

```sh
../.venv/bin/python -B tests/test_gan_research.py
../.venv/bin/python -B run.py all
../.venv/bin/python -B figures.py
```

You can also name stages: `run.py tune train realism search repair`. Each one uses the files written by the stage before it. Everything runs on CPU in eight processes.

The first run downloads 22 MB of port data from a pinned commit and checks its hash. It also needs the Favorita tensor already in `../baselinesimulation/data_files/`.

**Do not commit `data/`.** It holds the extracted incidents and trained models and is git-ignored. Kaggle's rules forbid passing the Favorita data on, and the port data states no licence.

## Limits of the prototype

- **Little data.** There are 122 surges and slumps for training. Applying the same detection rule to time-shuffled sales finds about 49, so many are probably ordinary noise.
- **No large disaster in training.** The 2016 earthquake falls in the test period.
- **Sales are not demand.** A slump may be a stockout, and a surge may be a promotion.
- **Mixed time scales.** Sales incidents are weekly and port incidents are daily. Both are replayed as simulator periods.
- **Combined shocks are assembled, not learned.** The two data sources share no place or date, so the generator cannot learn how surges and capacity losses occur together. The search chooses their timing.
- **One small network.** It has one warehouse, five stores and a rule-based policy. No LLM or neural policy has been attacked yet.
- **The LLM branch is not in the comparison.** Its proposal code is not in that branch, so its scenarios could not be rerun under this budget.
