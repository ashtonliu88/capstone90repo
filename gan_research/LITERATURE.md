# Which part comes from which paper

Section 1 maps every component of the code to its source. Section 2 lists the papers that limit what we can claim as new. Section 3 is the reference list, with a note on how much of each paper was read. BibTeX is in [`references.bib`](references.bib).

- Keys such as [G1] match the comments in the code.
- "Ours" means no paper we read supports that choice. It is a design decision to defend or test.
- Few papers were read cover to cover. Reopen a passage before quoting it in the report.

## 1. Components

### The GAN: [`ganstress/gan.py`](ganstress/gan.py)

| What the code does | Where | Source | What we changed |
|---|---|---|---|
| Critic loss with gradient penalty, λ = 10, five critic steps, Adam β = (0, 0.9) | `train_gan`, `gradient_penalty`, `Config` | [G1] Eq. 3, Algorithm 1 | Learning rate chosen on validation incidents |
| Two-sided penalty | `gradient_penalty` | [G1] §4 and App. C | None. The paper found no significant difference from one-sided |
| No batch normalisation in the critic | `Critic` | [G1] §4 | None |
| Penalty differentiates the profile only, with the same condition at both ends | `gradient_penalty` | [G3] Eq. 13; [G4] Algorithm 1 | We also ignore cells after the event ends (ours) |
| Softmax output passed straight to the critic | `Generator.forward` | [G1] §5.5 does this for text | Used here to get a non-negative shape with unit area. The mask is ours |
| Condition concatenated in both networks | `Generator`, `Critic` | [G5] §3.2 | None |
| One-hot incident type and severity class | `condition` | [A2] pp. 8–10 | Three classes per type, split at training tertiles (ours) |
| Coarse severity classes, never a unique number per event | `severity_edges` | [G3] App. C.2: with one real sample per condition the generator repeats that sample | Our response to that warning |
| Shape learned separately from severity | `scaled`, `search.project` | [G6] §4.2 | They generate each series' range. We set severity from the disruption budget |
| Rare incident types drawn by log frequency | `train_gan` | [G4] §4.3 | None |
| Optional packing: the critic sees several samples at once | `Critic(pac)` | [G7] §2 | Tested in tuning, because [G4] Table 3 found no gain with this loss |
| Averaged generator weights | `train_gan` (`avg`) | [G8] Eq. 2 | Decay 0.999, not 0.9999, because our runs are short |
| Critic gap logged on held-out incidents | `train_gan` | [G1] §5.6; [G9] Eq. 1 | Checkpoints are picked by validation error, not by critic loss |
| Convolutional or dense critic, never recurrent | `Critic` | [G10] could not get Wasserstein training to work with recurrent networks | The choice between the two is tuned |
| Network sizes, 16-step length, 8 latent numbers | `Generator`, `Critic` | Ours | |
| Conditional VAE baseline | `VAE`, `train_vae` | [G12] | Shares the GAN's generator so the comparison is fair |

### The training incidents: [`ganstress/data.py`](ganstress/data.py)

| What the code does | Source | What we changed |
|---|---|---|
| An incident runs from onset to recovery | [R3] §4.1 | Applied to demand surges by analogy. The paper covers infrastructure |
| Severity is the area between normal and actual | [D3] p. 737 | Same analogy |
| Condition on size and duration, not on cause | [D5] p. 6: impact often depends on duration, not cause | |
| Port closures around tropical cyclones | [D2] repository, `docs/port_reference_data.md` §1 | Busy ports only (10 or more calls a day). We add a recovery path |
| Surges and slumps in weekly store sales | Data: [D1]. Detection rule: ours | See the noise estimate in [RESULTS.md](RESULTS.md) |

### Realism checks: [`ganstress/realism.py`](ganstress/realism.py)

| Check | Source |
|---|---|
| Distributions and autocorrelation, separately for each incident type | [A2] Figs. 4, 5 and 10 |
| Statistics per curve, never on the average curve | [R3] p. 25 |
| MMD with a permutation test | Reported in [A1] Table 3. The original kernel test paper was not opened |
| Real against real as the noise floor | [A3] Table 1 |
| Density and coverage | [R1] Eqs. 4–5 |
| Copying of training data | [R2] Definition 2.1, §3.1 |
| Do policies lose as much under generated incidents as under real ones? | Idea from [A3]. We use it as a check, not as a training loss |
| Simple baselines such as jittered resampling | [R4] and [R5]: they often match or beat deep models on small data |

### Search for coordination failures: [`ganstress/search.py`](ganstress/search.py)

| What the code does | Source | What we changed |
|---|---|---|
| Freeze the generator, then search its latent space with a black-box optimiser | [S1] Algorithm 1; [S2] §3–4 | Cross-entropy method instead of CMA-ES |
| Cross-entropy method, elite share 0.2, smoothing 0.8 | [S6] Algorithm 1, p. 9 | Populations of 40, with every round charged to the budget |
| Penalty for leaving the generator's normal range | [S4] Eq. 10; [S3] Eqs. 7 and 10. [S1] §5.2 shows the drift it prevents | Starts beyond radius √d, as [S5] p. 10 suggests |
| Fit a cheap predictor, simulate only the most promising samples | [S7] Algorithm 1 | GAN samples instead of diffusion samples |
| Random search as a full competitor | [S12] Table 2 and [S14] Table 1: close to CMA-ES at equal budget | |
| Geometric-decay baseline shape | [D4] Eq. 1 | |
| Every simulator call is charged, calibration included | [S11] §3, p. 9 | One unit is one policy on one demand path |
| Interaction score `S(D+M) − S(D) − S(M) + S(0)` | Our project plan, `plansanddocs/adversarial_environments.md` | [S11] Definition 2.7 defines a coordination failure but says its test cannot attribute one |
| Zeroth-order search rather than simulator gradients | [S13] p. 2: gradients are biased at jumps, such as a dropped message | |
| Near-duplicates removed at 0.9 similarity | The LLM branch of this repository | |

### Repair and fresh attack: [`ganstress/repair.py`](ganstress/repair.py), `run.py`

| What the code does | Source |
|---|---|
| Repair on normal and failure paths together, with a limit on normal cost | [S3] Table 3: tuning on failures first hurt normal driving |
| Freeze the policy before the new attack | [S9] §6.3 |
| Replaying old failures is the weak test, a new search is the real one | [S8] §6: the old attacker fell from 87% to about 10% wins, and a retrained one won as often as before |
| Several attackers, worst case reported, and a second attack at four times the budget | [S9] §6.1 and 6.3 |
| Interquartile mean and bootstrap intervals over seeds | [S10] p. 3 |

## 2. What already exists

These papers rule out the broad claim. We should not write "first".

| Already done | By |
|---|---|
| Conditional WGAN-GP for supply-chain stress tests | [A1] |
| GAN disruptions fed to a logistics optimiser | [A4] |
| Generated events with onset, intensity, duration and combinations, replayed in an inventory simulation to compare strategies | [A6]. This one is closest to us |
| Working backwards from a target loss | [A5] |
| Generated outage-to-recovery curves | [A7], for power grids with flow matching |
| Judging a generator by the losses of several strategies | [A3] |
| A conditional GAN trained to raise operating cost | [A9], for power dispatch. Realism collapsed when the cost term was too strong |

We did not find a paper that attributes a failure to a coordination rule through paired replays, compares generators at equal shock size and equal simulator budget, and then attacks the repaired policy again, all for inventory. Our search was limited, so this is "not found", not "does not exist".

**A caution on [A1].** Cite it for the framing and architecture. Do not use it as evidence that a GAN works better:

- Its 60.5% figure is a rise in simulated inoperability against the authors' own simulated scenarios.
- It names a circularity problem itself (§3.3): the same simulator makes the training data and does the scoring.
- The authors' public repository holds one plotting script and no training code. The script's function for the training curves is documented as generating synthetic data, and running it reproduces the published Fig. 4 closely. That does not show that no GAN was trained. Ask the authors before relying on the curve.

## 3. References

"Read" says which parts were opened for this project.

### GAN method

- **[G1]** Gulrajani, Ahmed, Arjovsky, Dumoulin, Courville (2017). *Improved Training of Wasserstein GANs.* [arXiv:1704.00028](https://arxiv.org/abs/1704.00028). Read: main text and most appendices.
- **[G2]** Arjovsky, Chintala, Bottou (2017). *Wasserstein GAN.* [arXiv:1701.07875](https://arxiv.org/abs/1701.07875). Read: most of the main text. Its §4.2 is why we never rank generators by critic value.
- **[G3]** Adler, Öktem (2018). *Deep Bayesian Inversion.* [arXiv:1811.05910](https://arxiv.org/abs/1811.05910). Read: the conditional WGAN theory and losses, not the imaging results.
- **[G4]** Xu, Skoularidou, Cuesta-Infante, Veeramachaneni (2019). *Modeling Tabular data using Conditional GAN* (CTGAN). [arXiv:1907.00503](https://arxiv.org/abs/1907.00503). Read: pp. 1–11 and 15. We follow the paper. The released code mixes conditions in the penalty and has a restrictive licence, so none of it is used.
- **[G5]** Mirza, Osindero (2014). *Conditional Generative Adversarial Nets.* [arXiv:1411.1784](https://arxiv.org/abs/1411.1784). Read: §3.2.
- **[G6]** Lin, Jain, Wang, Fanti, Sekar (2020). *Using GANs for Sharing Networked Time Series Data* (DoppelGANger). [arXiv:1909.13403](https://arxiv.org/abs/1909.13403). Read: parts of §4–5, App. B.
- **[G7]** Lin, Khetan, Fanti, Oh (2018). *PacGAN: The power of two samples in generative adversarial networks.* [arXiv:1712.04086](https://arxiv.org/abs/1712.04086). Read: §2, parts of §3.
- **[G8]** Yazıcı, Foo, Winkler, Yap, Piliouras, Chandrasekhar (2019). *The Unusual Effectiveness of Averaging in GAN Training.* [arXiv:1806.04498](https://arxiv.org/abs/1806.04498). Read: §3 and 5.
- **[G9]** Karras, Aittala, Hellsten, Laine, Lehtinen, Aila (2020). *Training Generative Adversarial Networks with Limited Data.* [arXiv:2006.06676](https://arxiv.org/abs/2006.06676). Read: pp. 1–6, 8–9, 12.
- **[G10]** Esteban, Hyland, Rätsch (2017). *Real-valued (Medical) Time Series Generation with Recurrent Conditional GANs.* [arXiv:1706.02633](https://arxiv.org/abs/1706.02633). Read: §3, 4.1, 6.
- **[G11]** Mescheder, Geiger, Nowozin (2018). *Which Training Methods for GANs do actually Converge?* [arXiv:1801.04406](https://arxiv.org/abs/1801.04406). Read: §3.1–3.3. Counter-evidence: WGAN-GP can circle the optimum without settling, one more reason for averaged weights.
- **[G12]** Desai, Freeman, Wang, Beaver (2021). *TimeVAE.* [arXiv:2111.08095](https://arxiv.org/abs/2111.08095). Read: §3.3–5.

### Applied scenario generation

- **[A1]** Khakifirooz, Fathi (2026). *A symbiotic generative adversarial network framework for supply chain stress-testing.* International Journal of Production Research. [doi:10.1080/00207543.2026.2658137](https://doi.org/10.1080/00207543.2026.2658137). Read: all.
- **[A2]** Chen, Wang, Kirschen, Zhang (2018). *Model-Free Renewable Scenario Generation Using Generative Adversarial Networks.* [arXiv:1707.09676](https://arxiv.org/abs/1707.09676). Read: pp. 1–10. It clips weights and does not use a gradient penalty.
- **[A3]** Cont, Cucuringu, Xu, Zhang (2025 version). *Tail-GAN: Learning to Simulate Tail Risk Scenarios.* [arXiv:2203.01664](https://arxiv.org/abs/2203.01664). Read: about 25 of its pages. On five stocks, replaying history had 10.4% tail error, Tail-GAN 10.1% and a plain WGAN 26.9% (Table 8).
- **[A4]** Wang, Camur, Choudhuri, Li (2026). *Data-Driven Stress Testing of Intermodal Freight Networks Using GAN-Generated Disruption Scenarios.* [arXiv:2609.17373](https://arxiv.org/abs/2609.17373). Read: pp. 1–12. The "over 25%" cost rise is one of three generated scenarios.
- **[A5]** Smith, Gaiewski, Dulin, Williams, Keisler, Jin, Linkov (2025). *Reverse Stress Testing for Supply Chain Resilience.* [arXiv:2511.07289](https://arxiv.org/abs/2511.07289). Read: about 12 of its pages.
- **[A6]** Chu, Chen (2026). *Generative AI-Enabled Resilience Assessment of Manufacturing Supply Chains.* International Journal of Simulation Modelling 25(3), 524–535. [doi:10.2507/IJSIMM25-3-CO14](https://doi.org/10.2507/IJSIMM25-3-CO14). Read: all.
- **[A7]** Zhu, Qiu, Xie (2026). *OutageDiT: A Foundation Model for Power Outage Forecasting and Scenario Generation.* [arXiv:2609.01896](https://arxiv.org/abs/2609.01896). Read: all.
- **[A8]** Ahmad, Dobson (2026). *Typical models of the distribution system restoration process.* [arXiv:2603.16841](https://arxiv.org/abs/2603.16841). Read: all. Not used in code. It gives fitted recovery shapes that would make a stronger parametric baseline.
- **[A9]** Liang, Mieth, Dvorkin (2021). *Operation-Adversarial Scenario Generation.* [arXiv:2110.02152](https://arxiv.org/abs/2110.02152). Read: excerpts, Eqs. 5–7, Table I. The reason we keep the failure score out of GAN training.

### Realism and small data

- **[R1]** Naeem, Oh, Uh, Choi, Yoo (2020). *Reliable Fidelity and Diversity Metrics for Generative Models.* [arXiv:2002.09797](https://arxiv.org/abs/2002.09797). Read: §3.2–3.3.
- **[R2]** Meehan, Chaudhuri, Dasgupta (2020). *A Non-Parametric Test to Detect Data-Copying in Generative Models.* [arXiv:2004.05675](https://arxiv.org/abs/2004.05675). Read: Definition 2.1, §3.1.
- **[R3]** Poulin, Kane (2021). *Infrastructure Resilience Curves: Performance Measures and Summary Metrics.* Reliability Engineering & System Safety 216, 107926. [arXiv:2102.01009](https://arxiv.org/abs/2102.01009). Read: about 16 of its pages.
- **[R4]** Shrivastava (2026). *Below what training size do deep tabular generators stop beating trivial baselines?* [arXiv:2610.03500](https://arxiv.org/abs/2610.03500). Read: abstract, main result, limitations. Preprint, tabular data only.
- **[R5]** Amorim, Cerqueira, Santos, Azevedo, Soares (2026). *Benchmarking Time Series Generation Methods for Privacy-Preserving Forecasting.* [arXiv:2608.10891](https://arxiv.org/abs/2608.10891). Read: §4.2, 5, discussion. Preprint, and no GAN is tested.

### Search, attack and repair

- **[S1]** Bontrager, Roy, Togelius, Memon, Ross (2018). *DeepMasterPrints: Generating MasterPrints for Dictionary Attacks via Latent Variable Evolution.* [arXiv:1705.07386](https://arxiv.org/abs/1705.07386). Read: all but p. 7.
- **[S2]** Volz, Schrum, Liu, Lucas, Smith, Risi (2018). *Evolving Mario Levels in the Latent Space of a Deep Convolutional Generative Adversarial Network.* [arXiv:1805.00728](https://arxiv.org/abs/1805.00728). Read: all but p. 7.
- **[S3]** Rempe, Philion, Guibas, Fidler, Litany (2022). *Generating Useful Accident-Prone Driving Scenarios via a Learned Traffic Prior* (STRIVE). [arXiv:2112.05077](https://arxiv.org/abs/2112.05077). Read: method, Tables 1–3.
- **[S4]** Corso, Moss, Koren, Lee, Kochenderfer (2021). *A Survey of Algorithms for Black-Box Safety Validation of Cyber-Physical Systems.* JAIR 72, 377–428. [arXiv:2005.02979](https://arxiv.org/abs/2005.02979). Read: pp. 1–16 and 27–30, in excerpts.
- **[S5]** Fontaine, Nikolaidis (2021). *Differentiable Quality Diversity.* [arXiv:2106.03894](https://arxiv.org/abs/2106.03894). Read: excerpts, limitations on p. 10.
- **[S6]** O'Kelly, Sinha, Namkoong, Duchi, Tedrake (2018). *Scalable End-to-End Autonomous Vehicle Testing via Rare-event Simulation.* [arXiv:1811.00145](https://arxiv.org/abs/1811.00145). Read: pp. 3–9.
- **[S7]** Khandait, Biswas, Okamoto, Hoxha, Fainekos, Pedrielli (2026). *Diffusion-Guided Search via Exponential Tilting (DiffTilt).* [arXiv:2607.23134](https://arxiv.org/abs/2607.23134). Read: pp. 1–4 and 8–11, in excerpts.
- **[S8]** Gleave, Dennis, Wild, Kant, Levine, Russell (2020). *Adversarial Policies: Attacking Deep Reinforcement Learning.* [arXiv:1905.10615](https://arxiv.org/abs/1905.10615). Read: main text, §6 closely.
- **[S9]** Athalye, Carlini, Wagner (2018). *Obfuscated Gradients Give a False Sense of Security.* [arXiv:1802.00420](https://arxiv.org/abs/1802.00420). Read: excerpts, §6 closely.
- **[S10]** Agarwal, Schwarzer, Castro, Courville, Bellemare (2021). *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* [arXiv:2108.13264](https://arxiv.org/abs/2108.13264). Read: excerpts.
- **[S11]** Gross, Betten, Spieker (2026). *Testing for Coordination Failures in Cooperative Multi-Agent Reinforcement Learning* (DisQ). [arXiv:2611.27368](https://arxiv.org/abs/2611.27368). Read: pp. 1–3, excerpts of pp. 4–22.
- **[S12]** Hanselmann, Renz, Chitta, Bhattacharyya, Geiger (2022). *KING: Generating Safety-Critical Driving Scenarios for Robust Imitation via Kinematics Gradients.* [arXiv:2204.13683](https://arxiv.org/abs/2204.13683). Read: excerpts, Table 2.
- **[S13]** Suh, Simchowitz, Zhang, Tedrake (2022). *Do Differentiable Simulators Give Better Policy Gradients?* [arXiv:2202.00817](https://arxiv.org/abs/2202.00817). Read: excerpts of pp. 1–2.
- **[S14]** Fontaine, Liu, Khalifa, Modi, Togelius, Hoover, Nikolaidis (2020). *Illuminating Mario Scenes in the Latent Space of a Generative Adversarial Network.* [arXiv:2007.05674](https://arxiv.org/abs/2007.05674). Read: pp. 5–7.

### Data and disruption modelling

- **[D1]** Corporación Favorita (2017). *Grocery Sales Forecasting.* [Kaggle competition](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting). The rules (section 7B) forbid passing the data to people outside the competition, so extracted incidents stay in the git-ignored `data/` folder.
- **[D2]** Joo, Cheon, Lee (2026). *How LLM Ordering Agents Respond to Imperfect Typhoon Warnings in a Multi-Echelon Supply Chain.* [arXiv:2611.39259](https://arxiv.org/abs/2611.39259). The PDF names three authors, the arXiv record two. Its [repository](https://github.com/HanseonJoo/How-LLM-Ordering-Agents-Respond-to-Imperfect-Typhoon-Warnings-in-a-Multi-Echelon-Supply-Chain) supplies the port data, taken from [IMF PortWatch](https://portwatch.imf.org/) and [IBTrACS](https://doi.org/10.25921/82ty-9e16). The code is MIT licensed. No licence is stated for the data, so we download it and do not commit it.
- **[D3]** Bruneau et al. (2003). *A Framework to Quantitatively Assess and Enhance the Seismic Resilience of Communities.* Earthquake Spectra 19(4), 733–752. [doi:10.1193/1.1623497](https://doi.org/10.1193/1.1623497). Read: pp. 733–745.
- **[D4]** Jain, Girotra, Netessine (2022). *Recovering Global Supply Chains from Sourcing Interruptions: The Role of Sourcing Strategy.* Manufacturing & Service Operations Management 24(2), 846–863. [doi:10.1287/msom.2021.0967](https://doi.org/10.1287/msom.2021.0967). Read: selected pages.
- **[D5]** Simchi-Levi et al. (2015). *Identifying Risks and Mitigating Disruptions in the Automotive Supply Chain.* Interfaces 45(5), 375–390. [doi:10.1287/inte.2015.0804](https://doi.org/10.1287/inte.2015.0804). Read: selected pages of the submitted manuscript.
