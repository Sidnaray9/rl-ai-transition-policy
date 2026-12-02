# Suppress or Adapt? Learned AI-Transition Policy Under a Reserve-Currency Constraint

When my reinforcement learning government is penalised for reserve-currency erosion, it protects the currency by suppressing AI adoption, and final output falls 5.7x. A retraining-based alternative in the same custom macroeconomic simulator keeps 57% of the reserve gain at 2.2x the output.

![Regulation ablation: final reserve, unemployment, output, erosion, policy mix and AI adoption for three agents](assets/regulation_ablation.png)
*Stress scenario, means over 5 training seeds, error bars are s.d. across seeds. Capping the regulation lever makes the agent switch to taxation-funded retraining.*

## Why I built this
High public debt with an eroding reserve currency is an old trap, and AI that displaces labour faster than workers retrain is a new shock. They have never hit a dominant economy at the same time. I wanted to know what a learned stabilisation policy does when both act at once, which instrument it reaches for, and what that choice costs. This was my MSc dissertation in AI; the full paper is in [`docs/suppress-or-adapt.pdf`](docs/suppress-or-adapt.pdf).

## What I did
- Built a stylised quarterly environment (Gymnasium) in which a government sets taxation, retraining spend, transfers and AI regulation, while firms and workers follow fixed behavioural response rules. Reserve-currency advantage is endogenous: it erodes with debt, external shocks and unemployment, and erosion accelerates past a tipping threshold.
- Verified every mechanism in isolation with 26 unit tests before training any agent.
- Trained PPO (Stable-Baselines3 at library defaults, no per-configuration tuning) with 5 seeds x 300k steps per configuration, and compared it with a rule-based counter-cyclical policy and a random policy in calm and stress regimes.
- Swept the reward weight on reserve erosion from 0 to 0.6, then ran a causal ablation that caps the regulation lever at 0.20 to test whether regulation is the only channel the agent can use.
- Audited my own results. An earlier calibration made the headline finding true by construction (shock erosion alone exceeded the buffer to the tipping point before any policy acted). I documented the arithmetic, retracted three findings, changed three coefficients and kept both calibrations reproducible.

## Results
Every number is a mean over 5 training seeds; ± is the s.d. across seeds. The environment is deterministic, so dispersion is across training seeds, not episodes. Baselines are deterministic and have a single value.

**Robustness under regime shift** (mean episode reward, higher is better)

| Policy | Calm evaluation | Stress evaluation |
|---|---|---|
| PPO trained in calm | -3.063 ± 0.014 | -4.839 ± 0.052 |
| PPO trained in stress | -3.425 ± 0.075 | -5.150 ± 0.047 |
| Rule-based counter-cyclical | -3.434 | -19.645 |
| Random | -16.132 | -40.794 |

**What the agent does when it is penalised for reserve erosion** (stress scenario)

| | No reserve penalty | Penalty w = 0.6 | Penalty w = 0.6, regulation capped at 0.2 |
|---|---|---|---|
| Mean AI regulation | 0.242 ± 0.038 | 0.929 ± 0.143 | 0.200 ± 0.000 |
| Mean retraining spend | 0.002 ± 0.003 | 0.000 ± 0.000 | 0.411 ± 0.039 |
| Mean AI adoption | 0.670 ± 0.025 | 0.261 ± 0.065 | 0.664 ± 0.000 |
| Mean unemployment | 8.46 ± 0.01% | 7.27 ± 0.45% | 7.81 ± 0.04% |
| Final reserve index | 0.538 ± 0.000 | 0.557 ± 0.007 | 0.549 ± 0.001 |
| Final output index | 0.195 ± 0.075 | 0.034 ± 0.005 | 0.076 ± 0.006 |

Every row is mean ± s.d. over the 5 seeds, computed from the per-seed values in `results/diagnostics_v2.json` (population s.d., the same convention as `results/diagnostics_v2.txt`). An s.d. of 0.000 means the seeds agree to three decimals (regulation is pinned at its 0.2 cap in the ablation).

PPO beats both baselines in both regimes, and the rule-based policy hits the reserve tipping point under stress (quarter 43) while no PPO policy does. Training under stress did not help: the calm-trained agent scores better in the stress regime too. The penalised agent defends the reserve almost entirely through AI regulation. Denied that lever, it substitutes into taxation-funded retraining, which closes the same displacement gap from the skills side, yet it scores 0.52 reward units worse under the same base objective (-5.892 vs -5.370). That points to the objective, not the optimiser: a conventional stabilisation reward will trade 2.2x output for about half a point of unemployment.

Limitations: the model is stylised and its coefficients are hand-calibrated to plausible ranges, not estimated, so no number here is a forecast. Under stress the economy shrinks under every policy, so the comparison is bad vs much worse. The growth path is the model's largest departure from US data, and global optimality of the learned policy is not established.

## Tech stack
Python, Gymnasium, Stable-Baselines3 (PPO), PyTorch, NumPy, Matplotlib. CPU only.

## How to run
```bash
git clone https://github.com/Sidnaray9/rl-ai-transition-policy.git
cd rl-ai-transition-policy
pip install -r requirements.txt
python test_env.py                   # 26 mechanism tests
EVAL_ONLY=1 python train_sweep.py    # re-evaluate the saved models (about 30 s), reproduces the sweep table exactly
python make_final_figures.py         # rebuild the figure set in results/final/
```

To retrain everything from scratch (about 4 hours on one CPU), run in order:

```bash
python train_ppo.py            # calm training             (~22 min)
python eval_stress.py          # zero-shot stress eval      (seconds)
python train_stress.py         # stress training + cross-evaluation (~25 min)
python train_sweep.py          # reserve-penalty sweep      (~91 min)
python train_ablation_reg.py   # regulation-cap ablation    (~25 min)
python diagnose_v2.py          # behaviour and erosion diagnostics
python make_final_figures.py
python follower_sensitivity.py # follower-rule perturbation check
python empirical_ranges.py     # plausibility check against FRED data
```

Scripts write `_v2` (final calibration) artefacts by default, so they never overwrite the archived Calibration-A results. `python verify_calibration_A.py` reproduces the arithmetic behind the retracted findings, and `python sanity_calibration_B.py` runs the no-learning design check.

## Project structure
```
ai_transition_env.py      core simulator: state, transitions, reserve erosion
gym_env.py                Gymnasium wrapper and the government reward
test_env.py               26 mechanism tests
sweep_common.py           shared rollout and reward-hacking detector
train_*.py, eval_*.py     training and evaluation steps (see How to run)
diagnose_v2.py            behavioural and erosion diagnostics
make_final_figures.py     final figure set and captions
verify_calibration_A.py   proof that the first calibration was tautological
data/                     four public FRED series used for the plausibility check
models/                   trained PPO checkpoints (both calibrations)
results/                  summaries and JSON outputs; results/final/ holds the figures
docs/                     paper (PDF) and the original design document
assets/                   figures used in this README
```

## What I'd do next
- Give transfers a demand channel, since instrument substitution depends on which levers are reachable and transfers are currently structurally dominated.
- Estimate the coefficients against FRED, IMF COFER and Treasury TIC data, starting with the growth block.
- Let one follower (firms or workers) learn, turning the leader-follower setup into a proper strategic game, and contrast commitment with discretion.

## Acknowledgements
Supervised by Tayyaba Irum. Built with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) (Raffin et al., 2021), [Gymnasium](https://gymnasium.farama.org/) and [PyTorch](https://pytorch.org/). Plausibility data from FRED, Federal Reserve Bank of St. Louis (series UNRATE, GDPC1, GFDEGDQ188S, DGS10). The framing draws on the AI Economist (Zheng et al., 2022), Acemoglu and Restrepo (2019, 2020) on automation and labour, Farhi and Maggiori (2018) on reserve currencies, and Eichengreen's *Exorbitant Privilege*.

## License
MIT

---
Built by Sid Narayanan · [LinkedIn](https://www.linkedin.com/in/siddharth-narayanan-19b86722a/) · [GitHub](https://github.com/Sidnaray9)
