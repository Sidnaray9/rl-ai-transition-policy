# Design Document

> **Note:** this is the original week-0 design specification, kept for transparency. The final study narrowed the scope (fixed-rule followers instead of best-responding agents, no commitment-vs-discretion experiment, a regulation-capping ablation added). See the README for what was actually built and found.
## Learning Robust AI-Transition Policy Under an Endogenous Financing Constraint

**Author:** Siddharth Narayanan
**Design doc version:** v0.1, Week 0 lock
**Status:** Living document. I will update the equations and ranges as calibration proceeds.

---

## 0. One-sentence thesis (my anchor)

> The US may be the first dominant power to face the ancient high-debt, eroding-reserve-currency
> fiscal-credibility trap AND a simultaneous AI-driven productivity-and-displacement shock, two
> forces that have never co-occurred in history. In this project I study how a *learned, committing*
> government stabilisation policy behaves, and where it fails, under an **endogenous** financing
> constraint and external shocks.

Everything below serves that sentence. If a feature doesn't serve it, it's out of scope.

---

## 1. What my contribution actually is (and is not)

My contribution is NOT "RL for economic policy" (done, AI Economist), "reserve-currency decline"
(done, Eichengreen), or "AI and labour displacement" (done, Acemoglu–Restrepo). It is the
**collision** of an old structural trap with a new technological shock, studied as a question of
**robustness of learned policy under regime shift**.

- **Economic-historical identity:** the reserve-currency trap, with the British post-WW1 case as the
  real-world proof the mechanism exists (and as a *control case with no AI*).
- **Machine-learning identity:** does a stabilisation policy learned in one regime hold or detonate
  when the regime shifts (reserve advantage erodes, shocks arrive) in ways it was not trained for?
  This is out-of-distribution / robustness of learned policy, a live ML question.

The relevance lives in the **environment**, not the RL. The RL is the lens. I should nail the
environment and the relevance is secured regardless of how fancy the learning is.

---

## 2. Key design decisions I have locked for Week 0

| Decision | Choice | Rationale |
|---|---|---|
| Solution concept | **Stackelberg**: government = leader (commits), firms + labour = followers (best-respond) | This is literally how macro policy works; gives me a *named, well-defined* equilibrium instead of "whatever IPPO converges to" |
| RL learner | **Government only** is the RL agent (PPO). Firms + labour are best-responding followers (heuristic / parametric, or lightweight learned) | Removes most multi-agent instability; sharpens the contribution onto the novel object |
| MAPPO | **Dropped.** Future work only | Time. Cooperative-MARL theory doesn't fit a general-sum 3-reward game cleanly anyway |
| Reserve advantage | **Endogenous**, feeds back on debt, deficits, instability | If exogenous, "de-dollarisation" does no mechanical work and the novelty evaporates |
| Headline experiment | **Commitment vs discretion** under tightening financing | Connects to Kydland–Prescott time-inconsistency; directly produces the "good short-term, detonates later" finding |
| Data role | **Calibration only**, never training | Agents learn from the simulator, not from a dataset. Data anchors plausible ranges |
| Time step | Quarterly (calibrates cleanly to FRED/COFER quarterly series) | |
| Observability | **Full observability** (all agents see full state). I will state this explicitly | Avoids accidentally building a Dec-POMDP |
| Agents | **Representative** agents, not heterogeneous populations | Scope |

---

## 3. State space (compact, interpretable)

I normalise all variables to plausible ranges for stability. Symbol, meaning, calibration anchor.

| Symbol | Meaning | Plausible range | Calibration source |
|---|---|---|---|
| `u_t` | Unemployment rate | ~3–10% | FRED **UNRATE** |
| `y_t` | Output / GDP level (index) | normalised to 1.0 at t0 | FRED **GDPC1** |
| `g_t` | Output growth | ~ -3% to +4% | derived from GDPC1 |
| `d_t` | Debt-to-GDP | ~80–180% | FRED **GFDEGDQ188S** |
| `r_t` | Borrowing cost (effective rate) | ~1–7% | FRED **DGS10** (and DGS3MO) |
| `A_t` | AI adoption intensity | 0–1 | Stanford AI Index / Census AI-use supplement (loose) |
| `S_t` | Workforce skill / adaptability | 0–1 | calibrated, not measured |
| `Res_t` | **Reserve advantage index** (endogenous) | 0–1 (1 = full "exorbitant privilege") | IMF **COFER** USD share trend, Treasury **TIC** holdings |
| `z_t` | Shock indicators (trade, tech-race, financial) | discrete regime flags | scenario design |

**Empirical hook for `Res_t`:** USD reserve share fell from ~72% (2001) to ~57% (2025Q3). Slow,
real, contested erosion, NOT collapse. My model studies the *gradual squeeze*, not a crash.

### 3.1 Modelling the rising power (China / multipolar drift)

**Decision: the rising power is an endogenous OUTSIDE OPTION, not a strategic agent.** I do not give
China a reward function, policy levers, or its own state. Modelling a second strategic sovereign would
turn this into a two-sovereign reserve-currency game, which is a different and much larger project,
breaks my timeline, and dilutes my real protagonist (the US policymaker). The rising power belongs on
the *environment* side of the ledger, alongside shocks, not as a co-protagonist.

**How it enters the model.** The rising power's pull is captured entirely through the responsiveness of
`Res_t` to US fundamentals. Reserve advantage erodes faster when US debt is high, deficits persistent,
or instability severe. So de-dollarisation is something the US partly *causes*, not something China
*does*. This is consistent with the economics literature: reserve status is about confidence in the
incumbent, not conquest by the challenger.

**Historical justification.** In the post-WW1 case the rising power was the US, but
Britain's predicament was driven by its own debt, its own gold-standard choice, and the structural
drift of capital toward a more productive economy, not by strategic American moves against sterling.
Incumbents lose reserve status primarily through their own fiscal deterioration. My `Res_t` captures
exactly that gravitational drift without needing the rival to "decide" anything.

**Scenario dimension (Option 1, chosen).** I represent the *pace and character* of multipolar drift as
a scenario axis: a **slow-diversification** regime vs a **fast-fragmentation** regime, implemented purely
as different `Res_t` erosion parameters. This slots into the existing scenario grid and lets me study
"gentle vs aggressive rival pull" with no strategic agent.

**Future work (not now).** A *reactive* (still non-strategic, no reward) rival rule that accelerates
erosion past thresholds; and beyond that, a genuine strategic second sovereign. Both explicitly out of
scope for this dissertation.

---

## 4. Action space

All actions **continuous, bounded, smoothed** (I penalise abrupt step changes).

**Government (RL leader):**
- `tax_t`, effective tax / AI-incentive lever
- `train_t`, retraining spend intensity
- `transfer_t`, transfer / UBI intensity
- `reg_t`, regulation strictness (slows AI adoption)

**Corporate (follower):**
- `invest_t`, AI investment intensity
- `hire_t`, hiring / labour-share intensity

**Labour (follower):**
- `reskill_t`, reskilling effort
- `part_t`, participation / job-search intensity

---

## 5. Transition dynamics (stylised, to be finalised during calibration)

These are the **intended mechanisms**, written as direction-of-effect first. I will pin the exact
functional forms and coefficients during calibration (Weeks 1–2). Each mechanism gets a **unit test**.

1. **AI adoption** rises with corporate investment, falls with regulation friction, saturates:
   `A_{t+1} = A_t + α·invest_t·(1 − A_t) − β·reg_t·A_t`  *(saturation via (1−A_t))*

2. **Skills** rise with retraining + labour effort, decay, diminishing returns:
   `S_{t+1} = S_t + γ·(train_t + reskill_t)·(1 − S_t) − δ·S_t`

3. **Output** grows with AI productivity, reduced by shocks and policy drag:
   `y_{t+1} = y_t·(1 + productivity(A_t, S_t) − drag(tax_t, reg_t) − shock(z_t))`

4. **Unemployment** rises when AI adoption outpaces skill growth, falls with hiring/adaptation:
   `u_{t+1} = u_t + λ·max(0, ΔA_t − ΔS_t) − μ·hire_t − ν·part_t`

5. **Debt** evolves from deficit + interest:
   `d_{t+1} = d_t·(1 + r_t − g_t) + deficit(train_t, transfer_t, tax_t)`

6. **Borrowing cost** rises with debt, falls with reserve advantage:
   `r_{t+1} = r_base + φ·d_t − ψ·Res_t + shock_r(z_t)`

7. **★ Reserve advantage (THE NOVEL ENDOGENOUS LOOP) ★**, erodes faster when debt is high,
   deficits persistent, or instability severe; optional tipping threshold:
   `Res_{t+1} = Res_t − ε₁·max(0, d_t − d_safe) − ε₂·instability(z_t, u_t) − drift`
   *(optional: if `Res_t < θ`, erosion accelerates, doom-loop regime)*

**The doom loop:** forced fiscal expansion leads to debt up leads to reserve advantage erodes leads
to borrowing cost up leads to debt dynamics worsen leads to reserve advantage erodes *faster*. This
is the self-reinforcing sovereign-debt spiral (Calvo / Cole–Kehoe in spirit). It must be able to
trigger in sanity plots *before* any RL runs.

### 5.1 Grounding and provenance of the equations 

I must be precise and honest about what is grounded and what is my own construction. There are THREE
levels, and only some are sourced. I will never overclaim.

**Level 1, direction of each effect: GROUNDED in the literature.** The sign of every relationship
comes from mainstream economics and I can cite it: higher debt raises borrowing costs (debt
sustainability, Blanchard r−g); AI outpacing skills causes displacement (Acemoglu–Restrepo);
counter-cyclical spending is the standard stabilisation response (optimal fiscal policy / Keynesian
stabilisation); reserve advantage lowers borrowing costs and erodes with mismanagement (Eichengreen,
Gourinchas–Farhi). When I say a mechanism is "grounded," I mean the *direction*, not the arithmetic.

**Level 2, functional form: LOGICAL construction, not sourced.** Why a multiplication here, why a
`(1 − A)` saturation term there: these are deliberately simple, standard modelling choices (e.g.
`(1 − A)` encodes "the more AI is already adopted, the less room to adopt more", a logistic/saturation
idea used throughout modelling). Defensible on logical grounds. I am NOT citing a paper that says AI
adoption follows exactly this curve.

**Level 3, exact coefficients (0.3, 0.5, 2.0, 0.04, ...): HAND-CHOSEN PLACEHOLDERS.** These have NO
empirical authority right now. I picked them so the simulation produces empirically *plausible ranges*
(unemployment ~4–6%, debt ~100–130%, r ~3%). This is exactly what the deferred "rigorous calibration
pass" would replace with data-estimated values.

**The one sentence I use to describe this honestly:** "The environment is a stylised model. The
direction and qualitative shape of each mechanism is grounded in the economic literature; the
functional forms are deliberately simple logical constructions; and the coefficients are
hand-calibrated to produce empirically plausible ranges rather than econometrically estimated."
Claiming the equations are "validated" or "estimated from data" would be FALSE. The project explicitly
embraces being stylised, so this honest scope is a strength, not a weakness.

**Special note on reserve advantage `Res`:** it is the most *constructed*, least *directly-measurable*
variable. There is NO "reserve advantage index" in FRED. It is an index I construct, calibrated against
real public proxies (IMF COFER dollar-share trend; US Treasury TIC foreign-holdings), which live at the
IMF and Treasury, not FRED, and which are *indicators* mapped onto my 0–1 index by judgment, not the
thing itself. I always present it as "an index I construct and calibrate against proxies," never as "a
measured quantity." This is the variable a reader is most likely to question.

---

## 6. Rewards

**Government (the one that matters most):**
`R_gov = −w1·u_t − w2·|g_t − g_target| − w3·max(0, d_t − d_cap) − w4·r_t − w5·policy_cost`
Encodes: stabilise society (low unemployment, stable growth) while staying fiscally credible
(penalise high debt & borrowing cost & excessive spending). I will **run reward-weight sensitivity**
so results aren't artefacts of arbitrary weights.

**Corporate (follower):** profit proxy from productivity & stable demand, minus taxes/regulation/
investment cost, minus penalty for severe instability.

**Labour (follower):** employment + wage-security proxy + skill gains, minus prolonged-unemployment
and adverse-macro penalties.

---

## 7. The "finding vs tautology" discipline (I WRITE THIS BEFORE RUNNING EXPERIMENTS)

A result that just reads back a coded assumption is **not a finding** (hearing my own echo).
A genuine finding comes from **interactions I did not directly encode**.

| Trivial (sanity-check only) | Non-trivial (candidate finding) |
|---|---|
| Retraining lowers unemployment (coded directly) | A retraining-heavy policy that's optimal under stable financing becomes *worse* once the reserve loop is active |
| Higher debt raises borrowing cost (coded directly) | A tipping point in `Res_t` past which any stabilisation attempt accelerates collapse |
| Regulation slows AI adoption (coded directly) | Non-monotonic optimal regulation: some adoption friction *helps* by smoothing the labour shock and protecting solvency |

I foreground non-trivial results and explicitly label trivial ones as sanity checks.

---

## 8. Baselines & evaluation

**Baselines:** (1) rule-based counter-cyclical stabilisation, (2) greedy corporate adoption,
(3) no-policy-change. **Optional upper bound:** simplified social-planner / DP solution so
"beats baselines" becomes "achieves X% of optimal."

**Evaluation:**
- Scenario grid: {fast/slow AI adoption} × {strong/weak reserve advantage} × {low/high shocks}
- **Multiple seeds, report CIs / IQR, never single-seed means** (RL reproducibility)
- Ablations: remove shocks / remove reserve feedback / remove retraining lever
- **Behavioural policy plots** (action vs debt level, action vs shock state). This IS the
  interpretability, since the PPO net is not interpretable in itself
- Success reframed as **Pareto front** across employment/debt/output, not "2 of 3 dimensions"
- **Failure-mode analysis**, the headline deliverable: find & document "good short-term,
  detonates under stress" cases

---

## 9. Calibration data (public, free, for plausibility, NOT training)

| Channel | Series | Source |
|---|---|---|
| Unemployment | UNRATE | FRED |
| Output / growth | GDPC1 | FRED |
| Debt-to-GDP | GFDEGDQ188S | FRED |
| Borrowing cost | DGS10, DGS3MO | FRED |
| **Reserve advantage** | USD reserve share; foreign Treasury holdings | **IMF COFER**, Treasury **TIC** |
| AI / automation | adoption & displacement magnitudes | Stanford AI Index, US Census AI-use supplement, Acemoglu–Restrepo (loose, I state this honestly) |

---

## 10. Must-cite literature (my minimum defensible set)

- **AI Economist**, Zheng, Trott, Socher et al. (2020 preprint; 2022 *Science Advances*,
  "Taxation policy design via two-level deep multi-agent RL"). *The* differentiation target.
- **Eichengreen, *Exorbitant Privilege*** (sterling-to-dollar transition; dollar today). Scholarly
  anchor for the reserve-currency framing (I use this *instead of* Dalio for citations).
- **Gourinchas & Farhi**, "exorbitant privilege" economics. **Kindleberger**, hegemonic stability.
- **Kydland & Prescott (1977)**, time inconsistency / commitment vs discretion. Anchors my
  headline experiment.
- **Acemoglu & Restrepo**, task-based automation, displacement vs productivity.
- **Optimal fiscal policy / Ramsey taxation**; **debt sustainability** (Blanchard r−g; Bohn).
- **Self-fulfilling sovereign debt crises**, Calvo; Cole–Kehoe (in spirit) for the doom loop.
- Dalio, *Principles for Dealing with the Changing World Order*, **introduction/motivation only**,
  flagged as the popular articulation, not the scholarly spine.

---

## 11. Scope discipline (what keeps this finishable)

- **Protected core (never cut):** government RL + endogenous reserve loop + multi-seed evaluation +
  failure-mode analysis + honest limitations + clean write-up.
- **Cut first, in order:** upper-bound benchmark, then commitment-vs-discretion (demote to
  qualitative), then shrink scenario grid to 2–3 most informative cells.
- **Never cut:** multi-seed reporting; the limitations section.
- History / Dalio / Eichengreen / empire-cycle live in **intro & discussion only**. The apparatus
  stays small and sharp. Big motivation, modest mechanism, honest about the gap.
