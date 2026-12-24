# Results of the GAN prototype

**In this prototype, the GAN did not beat simpler methods.** It learned believable disruption shapes from real incidents, and searching it found real coordination failures. But at equal budget it never clearly beat both simpler alternatives, searching unconstrained shapes and reusing real incidents. All four sources of failures led to the same repaired policy, and that repair held up against a new attack.

| Question | Answer here |
|---|---|
| Are GAN disruptions realistic? | Mostly. They are close to held-out incidents on average, but too smooth. Lightly altered real incidents are closer |
| Are they more damaging than conventional search finds? | No. Against unconstrained search, the GAN's best variant won on surges, tied when all three shocks were combined and lost on capacity |
| Are they more diverse? | No. Unconstrained search found the most distinct failures in all three tests |
| Do they give better repairs? | No. Every source of failures led to the same policy |
| Does the repair survive a new attack? | Yes, though combined shocks still do damage |

Comparison with the LLM branch and with diffusion is still open.

## 1. Training data

| Incident | Training | Validation | Test | Independent training groups |
|---|---:|---:|---:|---:|
| Demand surge | 48 | 16 | 56 | 31 weeks |
| Demand slump | 74 | 16 | 62 | 35 weeks |
| Capacity loss | 326 | 54 | 64 | 59 storms |

Splits follow time, store and storm, so no storm or onset week appears in two of them. When sales are shuffled in time, the detection rule still finds about 49 surges and slumps where the real training data has 122. Up to about 40% of those training examples may therefore be noise.

## 2. Training behaviour

![Critic gap and validation error](results/training.png)

- Eight setups were compared on validation incidents, three seeds each. A convolutional critic that sees four samples at once, at learning rate 1e-4, did best.
- Seeing four samples helped in every matched pair, although [G4] found no gain from it with this loss.
- The gradient norm stayed near its target of 1.
- After about 1,500 steps the critic's gap rises on training incidents, and later it falls on held-out ones. The critic is starting to memorise, as [G1] §5.6 warns for small data. We kept the checkpoint with the lowest validation error for each seed.

## 3. Realism

![Real and generated shapes](results/shapes.png)

![Distance to held-out incidents](results/realism.png)

Lower is closer to held-out incidents. W1 is the average gap across five curve statistics. The grey line shows real training incidents, for scale.

| | GAN | Best simple baseline |
|---|---:|---:|
| Surge, W1 | 0.60 | 0.57 (altered real incidents) |
| Slump, W1 | 0.39 | 0.26 (altered real incidents) |
| Capacity loss, W1 | 0.26 | 0.16 (altered real incidents) |

- **It does not copy.** Generated curves are about as close to the training data as unseen real ones are: 0.47 to 0.60, where 0.5 is ideal.
- **It does not collapse.** For a fixed condition its outputs still vary. The VAE's barely do: 0.04 to 0.08 of the spread among real incidents, against 0.24 to 0.32 for the GAN.
- **It is too smooth.** About 20% of real training slumps and capacity losses drop below a quarter of their average height at some point. In our samples the GAN never does this, and its curves vary 15–25% less within an event.
- **Test surges differ from training surges.** Even real training surges fail the same-distribution test in 62% of trials. The GAN fails in 46%.

## 4. Search at equal budget

![Damage found by each method](results/search.png)

Each method had up to 20,000 simulator runs and 20 seeds, and used the same shock size. The policy is the pilot's. Dots are interquartile means on 1,024 fresh demand paths, and lines are 95% bootstrap intervals. The axes do not start at zero.

Differences from unconstrained search (free shapes, CEM), paired by seed:

| Method | Surge | Capacity loss | All three |
|---|---:|---:|---:|
| GAN, surrogate | **+3.7** [0.9, 6.9] | −4.3 [−5.6, −3.0] | −2.7 [−6.8, 1.0] |
| GAN, CEM | +0.8 [−3.0, 4.6] | −4.1 [−5.5, −2.7] | −1.3 [−6.0, 3.6] |
| Real incidents, surrogate | **+3.4** [0.6, 6.7] | −2.8 [−4.6, −1.0] | −2.1 [−6.9, 2.7] |
| GAN, random sampling | −4.4 [−7.6, −1.2] | −6.6 [−8.1, −5.2] | −4.3 [−7.5, −1.3] |

- **Searching the GAN helps.** CEM beat random sampling from the same GAN by 5.3 on surges [2.0, 8.3] and 2.5 on capacity loss [1.2, 4.0]. With all three shocks the gain is unclear: 3.0 [−2.2, 8.6].
- **On surges, reusing real incidents does as well as the GAN.** With the same optimiser the difference is 0.3 [−1.8, 2.1]. The win over unconstrained search comes from realistic shapes, and a GAN is not needed to get them.
- **Damage and realism trade off.** Free shapes did the most damage on capacity loss, but they look least like real incidents. On a scale where 50 is typical and 100 is unlike anything seen, their best finds score 79 to 85. The GAN's score 43 to 67. Reused real incidents score 2 to 32, which is expected because they come from the training data.
- **The prior penalty kept the search inside the GAN's normal range.** The score changed by −0.9 to +1.3, and every interval includes zero.

The intervals are not corrected for the number of comparisons. The 20 seeds share five trained GANs, so the GAN intervals may be too narrow.

## 5. Repair and fresh attack

![Damage after repair](results/repair.png)

This stage starts from a policy tuned for ordinary cost. We repaired it on the failures found, allowing at most 2% extra ordinary cost, then froze it and ran three attackers with new seeds.

| | Tuned policy | Mean-demand rule | Repaired on failures |
|---|---:|---:|---:|
| When a request is missing, ship | nothing | 1 × mean demand | 2 × mean demand |
| Ordinary cost | 1,351 | 1,351 | 1,365 (+1.1%) |
| Cost on held-out old failures | 1,595 | 1,499 | 1,464 |
| New attack, surge | 33.4 | 11.6 | **2.6** |
| New attack, capacity loss | 21.4 | **12.8** | 17.7 |
| New attack, all three | 42.0 | 25.5 | **18.9** |

Attack rows show the strongest interaction score found at four times the search budget, averaged over 10 seeds. Every reduction from the tuned policy has a 95% interval above zero.

- **The failure source made no difference.** Random, real, unconstrained and GAN failures all led to the same three settings. A policy with three settings may be too simple to show a difference.
- **The hand-written rule is a strong competitor.** It costs nothing on ordinary paths and has the lowest interaction score on capacity loss. Total extra shortage there is still lower after the repair (200 against 238).
- **Part of the gain is extra stock.** The repair also raises the warehouse target, so not all of the improvement comes from better coordination.

**Change after seeing results.** The first version of this stage started from the pilot's untuned policy, and its repairs landed on the edge of the search grid. We widened the grid, tuned the starting policy first, added the mean-demand rule and doubled the attack seeds. Sections 3 and 4 were not changed.

## 6. What this means for the capstone

The equal-budget test is the strongest part to build on. It gives a fair answer even when that answer goes against the GAN. In order of value:

1. **Attack a richer policy**, such as the neural policy or an LLM agent, where the source of failures could matter.
2. **Put LLM and diffusion scenarios through the same test.** A new method only has to supply shapes to `search.Space`.
3. **Get better incidents.** Adding promotion data would remove false surges, and more supply-side data would help most.
4. **Fix the smoothness** by letting the generator switch individual periods off. Judge the change on new held-out data, because this test set has now been seen.
