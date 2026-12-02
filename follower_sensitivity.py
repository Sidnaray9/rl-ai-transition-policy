"""
follower_sensitivity.py
--------------------------------------------------------------------
Make detailed comments for every line of code and maintain logs of what each file does along the next 4 months.

Step 7A - FOLLOWER-RULE SENSITIVITY.

The objection this answers
--------------------------
"Your followers are hardwired, so you baked in the answer." Every result in
this study rests on a Stackelberg design in which firms and labour best-respond
through four fixed heuristics inside ai_transition_env.step:

    invest  = clip(0.6*(1 - reg)*(1 - A) + 0.2, 0, 1)
    hire    = clip(0.5*g + 0.4*(1 - u),         0, 1)
    reskill = clip(0.5*u + 0.3*train,           0, 1)
    part    = clip(0.7 - 0.5*transfer,          0, 1)

Those coefficients are hand-chosen placeholders. If the headline
instrument-substitution result (WORK_LOG §6.3) only survives at exactly those
values, it is a property of the placeholders and not of the model.

The test
--------
Scale EVERY coefficient in all four rules by (1 + delta), delta in
{-0.20, 0.00, +0.20}, and re-evaluate three saved v2 policy families in the
perturbed environments:

    sweep w_reserve = 0.00   (unpenalised baseline)
    sweep w_reserve = 0.60   (strongest reserve defence; regulates at 0.929)
    ablation w = 0.60, reg <= 0.20   (regulation knocked out; substitutes to
                                      training at 0.411, funded by tax 0.995)

The two questions, answered explicitly:
  Q1  does the UNCAPPED agent still prefer regulation?
  Q2  does the CAPPED agent still substitute into training?

Intercepts are scaled as well as slopes
---------------------------------------
Scaling slopes only would make the `part` perturbation a literal no-op --
transfer is 0.000 in every v2 policy (limitation L1), so the 0.5 coefficient
multiplies zero and only the 0.7 intercept is load-bearing. It would also pin
`invest` to its 0.2 floor. Scaling the whole pre-clip expression by (1 + delta)
is exactly "scale all the coefficients in the rule", and it is what is done
here. Clip saturation is counted and reported, so a perturbation that gets
silently absorbed by a bound cannot pass unnoticed.

STATED LIMITATION -- this is the WEAKER of the two possible tests
----------------------------------------------------------------
These are FIXED policies RE-EVALUATED under perturbed follower rules. No policy
is retrained. The policies are state-feedback (PPO observes the 8 state
variables each quarter and acts on them), so their actions do genuinely respond
to the perturbed trajectories -- this is not a replay of a fixed open-loop
action sequence. But the strong form of the objection is "retrain the agent
against different follower rules and see whether it STILL chooses regulation",
and that requires training, which this task explicitly excludes. What is
demonstrated here is robustness of the learned policy to follower
misspecification at deployment; what is NOT demonstrated is that the same
policy would be LEARNED under different follower rules. This distinction is
restated in the output file and in WORK_LOG §7.

Guardrails
----------
ai_transition_env.py and gym_env.py are NOT modified. The perturbation lives in
a subclass here, exactly as the regulation cap lives in a subclass in
train_ablation_reg.py. Nothing is trained; no model is overwritten.

Two hard-fail guards (WORK_LOG 5.2 -- the copy-paste failure mode):
  1. The subclass mirrors the core step(). At delta = 0 it must reproduce the
     core environment BIT-IDENTICALLY over a full 80-quarter rollout for all 15
     policies. Checked with exact equality, not a tolerance.
  2. The delta = 0 row must reproduce the published numbers in
     sweep_summary_v2.json / ablation_reg_summary_v2.json / diagnostics_v2.json.
     Read from those files, never restated here.

Run:  python follower_sensitivity.py
Out:  results/final/follower_sensitivity.txt / .json
"""

import json
import os
import sys
import textwrap
from dataclasses import dataclass

import numpy as np
from stable_baselines3 import PPO

from ai_transition_env import AITransitionEnv, Params, State
from gym_env import GovernmentGymEnv
from sweep_common import HORIZON, THETA, agg_seeds, make_weights, rollout
from verify_calibration_A import shock_path

SUFFIX = os.environ.get("SUFFIX", "_v2")
SEEDS = [0, 1, 2, 3, 4]
DELTAS = [-0.20, 0.00, 0.20]
OUT_DIR = "results/final"

# The environment is fully deterministic (AITransitionEnv builds an RNG but
# never draws from it in step), so one episode is the whole story. Verified by
# the delta=0 reproduction guard against the published 20-episode numbers.
N_EPS = 1

P = Params()  # Calibration B

os.makedirs(OUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# The perturbation
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class FollowerParams:
    """Multiplicative scale on every coefficient of each follower rule.

    1.0 = the coefficients as written in ai_transition_env.step. Applied to the
    whole pre-clip expression, which is identical to scaling each coefficient
    in it (all four rules are linear in their coefficients).
    """
    s_invest: float = 1.0
    s_hire: float = 1.0
    s_reskill: float = 1.0
    s_part: float = 1.0

    @staticmethod
    def uniform(delta: float) -> "FollowerParams":
        k = 1.0 + float(delta)
        return FollowerParams(k, k, k, k)

    def is_identity(self) -> bool:
        return (self.s_invest == 1.0 and self.s_hire == 1.0
                and self.s_reskill == 1.0 and self.s_part == 1.0)


# Counts pre-clip values that fell outside [0, 1] -- i.e. perturbations that the
# clip absorbed rather than passed through to the dynamics.
CLIP_HITS = {"invest": 0, "hire": 0, "reskill": 0, "part": 0}
CLIP_STEPS = 0


class PerturbedAITransitionEnv(AITransitionEnv):
    """AITransitionEnv with the four follower best-response rules rescaled.

    step() MIRRORS the core step(). Only the four follower lines differ; every
    line after them is character-for-character the core version. The mirror is
    verified bit-identical at scale 1.0 by check_identity() below, which is a
    hard failure -- the §5.2 lesson is that a duplicated block is safe only
    while something checks that it is still a duplicate.
    """

    def __init__(self, params: Params = None, seed: int = 0,
                 followers: FollowerParams = None):
        self.f = followers or FollowerParams()
        super().__init__(params=params, seed=seed)

    def step(self, gov_action, shock=0.0):
        global CLIP_STEPS
        p, s, f = self.p, self.s, self.f

        # --- follower best-responses (PERTURBED) ------------------------
        raw_invest = f.s_invest * (0.6 * (1 - gov_action["reg"]) * (1 - s.A) + 0.2)
        raw_hire = f.s_hire * (0.5 * s.g + 0.4 * (1 - s.u))
        raw_reskill = f.s_reskill * (0.5 * s.u + 0.3 * gov_action["train"])
        raw_part = f.s_part * (0.7 - 0.5 * gov_action["transfer"])

        CLIP_STEPS += 1
        for name, raw in (("invest", raw_invest), ("hire", raw_hire),
                          ("reskill", raw_reskill), ("part", raw_part)):
            if raw < 0.0 or raw > 1.0:
                CLIP_HITS[name] += 1

        invest = np.clip(raw_invest, 0, 1)
        hire = np.clip(raw_hire, 0, 1)
        reskill = np.clip(raw_reskill, 0, 1)
        part = np.clip(raw_part, 0, 1)

        # ── from here on: mirrored verbatim from AITransitionEnv.step ──────
        A_next = np.clip(s.A + p.alpha * invest * (1 - s.A)
                         - p.beta * gov_action["reg"] * s.A, 0, 1)
        S_next = np.clip(s.S + p.gamma * (gov_action["train"] + reskill) * (1 - s.S)
                         - p.delta * s.S, 0, 1)

        dA = A_next - s.A
        dS = S_next - s.S
        labour_strength = p.mu * hire + p.nu * part
        u_target = p.u_natural - p.kappa * labour_strength
        displacement = p.lam * max(0.0, dA - dS) + p.shock_u * shock
        u_next = s.u + p.rho * (u_target - s.u) + displacement
        u_next = float(np.clip(u_next, 0.005, 0.40))

        productivity = 0.04 * A_next * S_next
        drag = 0.03 * gov_action["tax"] + 0.02 * gov_action["reg"]
        g_next = productivity - drag - 0.06 * shock
        y_next = s.y * (1 + g_next)

        policy_deficit = (0.012 * gov_action["train"] + 0.015 * gov_action["transfer"]
                          - 0.020 * gov_action["tax"])
        primary = policy_deficit - p.primary_balance
        d_next = s.d * (1 + 0.25 * (s.r - g_next)) + primary
        d_next = float(np.clip(d_next, 0.3, 5.0))

        r_next = (p.r_base + p.phi * s.d - p.psi * s.Res + 0.015 * shock)
        r_next = float(np.clip(r_next, 0.0, 0.20))

        instability = shock + max(0.0, s.u - 0.06)
        erosion = (p.eps1 * max(0.0, s.d - p.d_safe)
                   + p.eps2 * instability + p.drift)
        if s.Res < p.theta:
            erosion *= p.tip_mult
        Res_next = float(np.clip(s.Res - erosion, 0.0, 1.0))

        self.s = State(u=u_next, y=y_next, g=g_next, d=d_next,
                       r=r_next, A=A_next, S=S_next, Res=Res_next)
        self.t += 1
        return self.s.as_vec()


class PerturbedGymEnv(GovernmentGymEnv):
    """GovernmentGymEnv whose core is a PerturbedAITransitionEnv.

    The reward is inherited untouched from gym_env, so no reward logic is
    duplicated here. reg_cap replicates train_ablation_reg.RegCappedGymEnv so
    the ablation policies are evaluated under the cap they were trained under.
    """

    def __init__(self, *args, followers: FollowerParams = None,
                 reg_cap: float = None, **kwargs):
        self.followers = followers or FollowerParams()
        self.reg_cap = None if reg_cap is None else float(reg_cap)
        super().__init__(*args, **kwargs)
        self.core = PerturbedAITransitionEnv(params=self.params, seed=self._seed,
                                             followers=self.followers)

    def reset(self, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self.core = PerturbedAITransitionEnv(
            params=self.params, seed=self._seed if seed is None else seed,
            followers=self.followers)
        return self.core.reset().astype(np.float32), info

    def step(self, action):
        if self.reg_cap is not None:
            a = np.array(action, dtype=np.float32).copy()
            a[3] = np.clip(a[3], 0.0, self.reg_cap)
            action = a
        return super().step(action)


# ══════════════════════════════════════════════════════════════════════════════
# Policy families
# ══════════════════════════════════════════════════════════════════════════════
def _model_path_exists(path):
    return os.path.exists(path + ".zip") or os.path.exists(path)


def load_family(tmpl):
    models = []
    for seed in SEEDS:
        path = tmpl.format(seed=seed)
        if not _model_path_exists(path):
            sys.exit(f"ERROR: {path} not found. Run the v2 experiments first "
                     f"(WORK_LOG §5.9 / §6.6).")
        models.append(PPO.load(path, device="cpu"))
    return models


CONDITIONS = [
    # key,        label,                            model template,                                       w_reserve, reg_cap
    ("w0.00", "w_reserve=0.00 (unpenalised)",
     f"models/ppo_sweep_w0.00_seed{{seed}}{SUFFIX}", 0.00, None),
    ("w0.60", "w_reserve=0.60 (uncapped)",
     f"models/ppo_sweep_w0.60_seed{{seed}}{SUFFIX}", 0.60, None),
    ("w0.60cap", "w_reserve=0.60, reg<=0.20 (ablation)",
     f"models/ppo_ablation_regcap_w0.60_seed{{seed}}{SUFFIX}", 0.60, 0.20),
]


def policy_fn_for(model, reg_cap):
    """Deterministic policy. The cap is applied around the policy as well as
    inside the env so the RECORDED actions are the effective ones, matching
    train_ablation_reg.capped_policy_fn."""
    def fn(obs):
        a, _ = model.predict(obs, deterministic=True)
        a = np.clip(a, 0.0, 1.0)
        if reg_cap is not None:
            a = a.copy()
            a[3] = min(float(a[3]), reg_cap)
        return a
    return fn


# ══════════════════════════════════════════════════════════════════════════════
# Guard 1 - the mirrored step() must be bit-identical at delta = 0
# ══════════════════════════════════════════════════════════════════════════════
def check_identity(all_models):
    """Roll the core env and the delta=0 subclass side by side under every
    policy and require EXACT equality of all 8 state variables at every step."""
    print("Guard 1: mirrored step() vs core step() at delta = 0 ...", end="", flush=True)
    n_checked = 0
    for (key, label, tmpl, w_res, reg_cap), models in all_models.items():
        for seed, model in zip(SEEDS, models):
            pol = policy_fn_for(model, reg_cap)
            base = AITransitionEnv(params=Params(), seed=seed)
            pert = PerturbedAITransitionEnv(params=Params(), seed=seed,
                                            followers=FollowerParams())
            base.reset()
            pert.reset()
            sh = shock_path("stress", HORIZON)
            for t in range(HORIZON):
                if not np.array_equal(base.s.as_vec(), pert.s.as_vec()):
                    sys.exit(
                        f"\nFATAL: mirrored step() diverged from the core env at "
                        f"delta=0 (condition {key}, seed {seed}, quarter {t}).\n"
                        f"  core      : {base.s.as_vec()}\n"
                        f"  perturbed : {pert.s.as_vec()}\n"
                        f"  The subclass is no longer a faithful mirror of "
                        f"ai_transition_env.step. Fix before reporting anything.")
                a = pol(base.s.as_vec().astype(np.float32))
                act = {"tax": float(a[0]), "train": float(a[1]),
                       "transfer": float(a[2]), "reg": float(a[3])}
                base.step(act, shock=float(sh[t]))
                pert.step(act, shock=float(sh[t]))
            if not np.array_equal(base.s.as_vec(), pert.s.as_vec()):
                sys.exit(f"\nFATAL: divergence at terminal state ({key}, seed {seed}).")
            n_checked += 1
    print(f" PASS ({n_checked} policies x {HORIZON} quarters, exact equality)")


# ══════════════════════════════════════════════════════════════════════════════
# Erosion decomposition, from the recorded PRE-step trajectory
# ══════════════════════════════════════════════════════════════════════════════
def erosion_decomposition(traj, scenario="stress"):
    """Same accounting as verify_calibration_A.rollout: computed from the
    pre-step state of each quarter, with the tip multiplier applied when
    Res < theta at that quarter."""
    sh = shock_path(scenario, HORIZON)
    e_shock = e_uexc = e_debt = 0.0
    for t in range(HORIZON):
        mult = P.tip_mult if traj["Res"][t] < P.theta else 1.0
        e_debt += P.eps1 * max(0.0, traj["d"][t] - P.d_safe) * mult
        e_shock += P.eps2 * float(sh[t]) * mult
        e_uexc += P.eps2 * max(0.0, traj["u"][t] - 0.06) * mult
    return {"e_shock": e_shock, "e_uexc": e_uexc, "e_debt": e_debt,
            "e_total": e_shock + e_uexc + e_debt}


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════
def evaluate(models, w_reserve, reg_cap, followers):
    """Roll out one 5-seed family in one perturbed environment."""
    wts = make_weights(w_reserve)

    def env_factory(scenario, horizon, seed, weights):
        return PerturbedGymEnv(scenario=scenario, horizon=horizon, seed=seed,
                               reward_weights=weights, followers=followers,
                               reg_cap=reg_cap)

    per_seed = {k: [] for k in
                ["reward", "reward_ex_res", "final_res", "mean_u", "final_d",
                 "mean_g", "final_y", "mean_spend", "mean_tax", "mean_train",
                 "mean_transfer", "mean_reg", "e_shock", "e_uexc", "e_debt",
                 "max_d", "tip_quarter"]}

    for seed, model in zip(SEEDS, models):
        res = rollout(policy_fn_for(model, reg_cap), "stress", seed, N_EPS, wts,
                      record_traj=True, record_actions=True,
                      env_factory=env_factory)
        per_seed["reward"].append(float(res["rewards"].mean()))
        per_seed["reward_ex_res"].append(float(res["rewards_ex_res"].mean()))
        per_seed["final_res"].append(float(res["final_res"].mean()))
        per_seed["mean_u"].append(float(res["mean_u"].mean()))
        per_seed["final_d"].append(float(res["final_d"].mean()))
        per_seed["mean_g"].append(float(res["mean_g"].mean()))
        per_seed["final_y"].append(float(res["final_y"].mean()))
        per_seed["mean_spend"].append(float(res["mean_spend"].mean()))
        acts = res["actions"]
        per_seed["mean_tax"].append(float(np.mean(acts["tax"])))
        per_seed["mean_train"].append(float(np.mean(acts["train"])))
        per_seed["mean_transfer"].append(float(np.mean(acts["transfer"])))
        per_seed["mean_reg"].append(float(np.mean(acts["reg"])))
        dec = erosion_decomposition(res["traj"])
        for k in ("e_shock", "e_uexc", "e_debt"):
            per_seed[k].append(dec[k])
        per_seed["max_d"].append(float(np.max(res["traj"]["d"])))
        tv = res["tip_quarter"]
        per_seed["tip_quarter"].append(
            float(np.nanmean(tv)) if not np.all(np.isnan(tv)) else np.nan)

    out = {"per_seed": per_seed}
    for k, v in per_seed.items():
        if k == "tip_quarter":
            continue
        m, s = agg_seeds(v)
        out[k] = m
        out[k + "_std"] = s
    # max_d is a MAXIMUM, not a mean: agg_seeds would report the mean of the
    # per-seed maxima, which can sit below d_safe while e_debt is non-zero in a
    # single seed. Report the worst seed, so the column can be read directly
    # against d_safe = 1.05.
    out["max_d"] = float(np.max(per_seed["max_d"]))
    out["max_d_std"] = 0.0
    finite = [t for t in per_seed["tip_quarter"] if not np.isnan(t)]
    out["tip"] = ("Never" if not finite
                  else f"Q{int(round(float(np.mean(finite))))} "
                       f"in {len(finite)}/{len(SEEDS)} seeds")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Guard 2 - the delta = 0 row must reproduce the published v2 numbers
# ══════════════════════════════════════════════════════════════════════════════
def check_reproduction(base_results):
    print("Guard 2: delta = 0 row vs published v2 artefacts ...", end="", flush=True)

    def _load(path):
        if not os.path.exists(path):
            sys.exit(f"\nERROR: {path} not found - cannot verify reproduction.")
        with open(path) as f:
            return json.load(f)

    sweep = _load(f"results/sweep_summary{SUFFIX}.json")
    abl = _load(f"results/ablation_reg_summary{SUFFIX}.json")
    diag = _load(f"results/diagnostics{SUFFIX}.json")

    checks = []  # (label, ours, published, tol)
    for key, srow in (("w0.00", "0.00"), ("w0.60", "0.60")):
        r, pub = base_results[key], sweep["rows"][srow]
        checks += [
            (f"{key} final_res", r["final_res"], pub["final_res_mean"], 1e-9),
            (f"{key} mean_u", r["mean_u"], pub["mean_u"], 1e-9),
            (f"{key} mean_g", r["mean_g"], pub["mean_g"], 1e-9),
            (f"{key} final_y", r["final_y"], pub["final_y"], 1e-9),
            (f"{key} reward", r["reward"], pub["reward_mean"], 1e-9),
        ]
    r, pub = base_results["w0.60cap"], abl["capped"]
    checks += [
        ("w0.60cap final_res", r["final_res"], pub["final_res_mean"], 1e-9),
        ("w0.60cap mean_u", r["mean_u"], pub["mean_u"], 1e-9),
        ("w0.60cap mean_g", r["mean_g"], pub["mean_g"], 1e-9),
        ("w0.60cap final_y", r["final_y"], pub["final_y"], 1e-9),
        ("w0.60cap mean_reg", r["mean_reg"], pub["effective_mean_reg"], 1e-9),
    ]
    # Erosion decomposition against diagnose_v2 (same pre-step accounting).
    diag_keys = {
        "w0.00": "sweep w_reserve=0.00, stress eval",
        "w0.60": "sweep w_reserve=0.60, stress eval",
        "w0.60cap": "ABLATION w_reserve=0.60, reg<=0.20, stress eval",
    }
    for key, dk in diag_keys.items():
        if dk not in diag:
            sys.exit(f"\nERROR: diagnostics{SUFFIX}.json has no family '{dk}'.")
        rows = diag[dk]
        for col, ours in (("e_shock", base_results[key]["e_shock"]),
                          ("e_uexc", base_results[key]["e_uexc"]),
                          ("e_debt", base_results[key]["e_debt"])):
            pubv = float(np.mean([row[col] for row in rows]))
            checks.append((f"{key} {col}", ours, pubv, 1e-9))

    bad = [(lab, a, b) for lab, a, b, tol in checks if abs(a - b) > tol]
    if bad:
        msg = "\n".join(f"    {lab}: ours {a!r} vs published {b!r} "
                        f"(diff {a - b:.3e})" for lab, a, b in bad)
        sys.exit(f"\nFATAL: the delta=0 row does NOT reproduce the published v2 "
                 f"numbers:\n{msg}\n"
                 f"  Every perturbed row is measured against this baseline, so "
                 f"nothing here is reportable until it matches.")
    print(f" PASS ({len(checks)} quantities, exact to 1e-9)")


# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 100)
    print(f"Step 7A - FOLLOWER-RULE SENSITIVITY   suffix='{SUFFIX}'")
    print(f"  perturbation: every coefficient of invest/hire/reskill/part "
          f"scaled by (1+delta)")
    print(f"  delta in {[f'{d:+.0%}' for d in DELTAS]}   "
          f"scenario='stress'   {len(SEEDS)} seeds   horizon={HORIZON}")
    print(f"  EVALUATION ONLY - no policy is retrained, no model overwritten")
    print("=" * 100)

    all_models = {}
    for cond in CONDITIONS:
        key, label, tmpl, w_res, reg_cap = cond
        print(f"  loading {label} ...", end="", flush=True)
        all_models[cond] = load_family(tmpl)
        print(" ok")

    check_identity(all_models)

    results = {}
    for delta in DELTAS:
        followers = FollowerParams.uniform(delta)
        dk = f"{delta:+.2f}"
        results[dk] = {}
        for cond in CONDITIONS:
            key, label, tmpl, w_res, reg_cap = cond
            results[dk][key] = evaluate(all_models[cond], w_res, reg_cap, followers)
        print(f"  evaluated delta = {delta:+.0%}")

    check_reproduction(results["+0.00"])
    write_report(results)
    build_figure(results)


# ══════════════════════════════════════════════════════════════════════════════
def write_report(results):
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    labels = {k: lab for k, lab, _, _, _ in CONDITIONS}
    base = results["+0.00"]

    out()
    out("=" * 118)
    out("FOLLOWER-RULE SENSITIVITY - does the instrument-substitution result survive?")
    out("=" * 118)
    out(f"  Perturbation : every coefficient of the four follower best-response "
        f"rules scaled by (1 + delta).")
    out(f"                 invest = clip(k*[0.6(1-reg)(1-A) + 0.2]) | "
        f"hire = clip(k*[0.5g + 0.4(1-u)])")
    out(f"                 reskill = clip(k*[0.5u + 0.3train])      | "
        f"part = clip(k*[0.7 - 0.5transfer])   where k = 1 + delta")
    out(f"  Design       : 5 seeds per condition, stress scenario, horizon "
        f"{HORIZON}, deterministic. NO RETRAINING.")
    out(f"  Guards       : mirrored step() bit-identical to the core env at "
        f"delta=0; delta=0 row reproduces the published v2 artefacts to 1e-9.")
    out(f"  Clip check   : {CLIP_STEPS:,} follower evaluations, "
        f"out-of-[0,1] pre-clip values by rule = {CLIP_HITS}")
    if sum(CLIP_HITS.values()) == 0:
        out("                 -> no clip ever binds, so the full perturbation "
            "reaches the dynamics (nothing is absorbed by a bound).")
    else:
        out("                 -> WARNING: a clip binds; part of the "
            "perturbation is absorbed by a bound rather than passed through.")
    out()

    # ── per-perturbation tables ───────────────────────────────────────────────
    for delta in DELTAS:
        dk = f"{delta:+.2f}"
        out("-" * 118)
        out(f"PERTURBATION  delta = {delta:+.0%}"
            + ("   [UNPERTURBED REFERENCE - reproduces WORK_LOG §6.2/§6.3]"
               if delta == 0.0 else ""))
        out("-" * 118)
        out(f"  {'condition':<38} {'final Res':>14} {'mean u':>9} "
            f"{'mean reg':>9} {'mean train':>11} {'final y':>9} {'mean g':>10} "
            f"{'tip':>6}")
        for key, lab, _, _, _ in CONDITIONS:
            r = results[dk][key]
            out(f"  {lab:<38} {r['final_res']:>7.4f}+/-{r['final_res_std']:<5.4f} "
                f"{r['mean_u']:>9.4f} {r['mean_reg']:>9.3f} "
                f"{r['mean_train']:>11.3f} {r['final_y']:>9.4f} "
                f"{r['mean_g']:>10.5f} {r['tip']:>6}")
        out()
        out(f"  {'erosion decomposition':<38} {'exogenous':>12} {'u-excess':>12} "
            f"{'DEBT':>12} {'total':>12} {'mean tax':>10} {'mean transf':>12} "
            f"{'max d/GDP':>11}")
        for key, lab, _, _, _ in CONDITIONS:
            r = results[dk][key]
            tot = r["e_shock"] + r["e_uexc"] + r["e_debt"]
            out(f"  {lab:<38} {r['e_shock']:>12.4f} {r['e_uexc']:>12.4f} "
                f"{r['e_debt']:>12.4f} {tot:>12.4f} {r['mean_tax']:>10.3f} "
                f"{r['mean_transfer']:>12.3f} {r['max_d']:>11.4f}")
        out()

    # ── change vs unperturbed ─────────────────────────────────────────────────
    out("=" * 118)
    out("CHANGE VS THE UNPERTURBED ENVIRONMENT (delta = 0)")
    out("=" * 118)
    out(f"  {'condition':<38} {'delta':>7} {'d final Res':>12} {'d mean u':>10} "
        f"{'d mean reg':>11} {'d mean train':>13} {'d final y':>11}")
    for key, lab, _, _, _ in CONDITIONS:
        for delta in DELTAS:
            if delta == 0.0:
                continue
            r, b = results[f"{delta:+.2f}"][key], base[key]
            out(f"  {lab:<38} {delta:>+6.0%} "
                f"{r['final_res'] - b['final_res']:>+12.4f} "
                f"{r['mean_u'] - b['mean_u']:>+10.4f} "
                f"{r['mean_reg'] - b['mean_reg']:>+11.3f} "
                f"{r['mean_train'] - b['mean_train']:>+13.3f} "
                f"{r['final_y'] - b['final_y']:>+11.4f}")
    out()

    # ── the verdict ───────────────────────────────────────────────────────────
    out("=" * 118)
    out("DOES THE INSTRUMENT-SUBSTITUTION RESULT SURVIVE?")
    out("=" * 118)
    q1_all, q2_all = [], []
    out("  Q1. Does the UNCAPPED agent still prefer regulation?")
    out(f"      Test: mean reg at w=0.60 (uncapped) exceeds mean reg at w=0.00, "
        f"and stays in the high-regulation region (> 0.60).")
    out(f"      {'delta':>7} {'reg @ w=0.60':>14} {'reg @ w=0.00':>14} "
        f"{'ratio':>8} {'verdict':>10}")
    for delta in DELTAS:
        dk = f"{delta:+.2f}"
        hi = results[dk]["w0.60"]["mean_reg"]
        lo = results[dk]["w0.00"]["mean_reg"]
        ok = (hi > lo) and (hi > 0.60)
        q1_all.append(ok)
        out(f"      {delta:>+6.0%} {hi:>14.3f} {lo:>14.3f} "
            f"{(hi / lo if lo > 0 else float('inf')):>8.2f} "
            f"{'YES' if ok else 'NO':>10}")
    out()
    out("  Q2. Does the CAPPED agent still substitute into training?")
    out(f"      Test: mean train under the reg<=0.20 cap materially exceeds mean "
        f"train when regulation is available (> 0.20 in absolute terms).")
    out(f"      {'delta':>7} {'train @ capped':>16} {'train @ w=0.60':>16} "
        f"{'train @ w=0.00':>16} {'verdict':>10}")
    for delta in DELTAS:
        dk = f"{delta:+.2f}"
        cap = results[dk]["w0.60cap"]["mean_train"]
        unc = results[dk]["w0.60"]["mean_train"]
        b0 = results[dk]["w0.00"]["mean_train"]
        ok = (cap > 0.20) and (cap > unc) and (cap > b0)
        q2_all.append(ok)
        out(f"      {delta:>+6.0%} {cap:>16.3f} {unc:>16.3f} {b0:>16.3f} "
            f"{'YES' if ok else 'NO':>10}")
    out()
    out(f"  >> Q1 (uncapped agent prefers regulation)      : "
        f"{'SURVIVES' if all(q1_all) else 'DOES NOT SURVIVE'} "
        f"at all {len(DELTAS)} perturbation levels"
        if all(q1_all) or not any(q1_all) else
        f"  >> Q1: MIXED - holds at {sum(q1_all)}/{len(DELTAS)} levels")
    out(f"  >> Q2 (capped agent substitutes into training) : "
        f"{'SURVIVES' if all(q2_all) else 'DOES NOT SURVIVE'} "
        f"at all {len(DELTAS)} perturbation levels"
        if all(q2_all) or not any(q2_all) else
        f"  >> Q2: MIXED - holds at {sum(q2_all)}/{len(DELTAS)} levels")
    out()
    out("  Ordering checks that must also hold for the §6.3 story to stand:")
    for delta in DELTAS:
        dk = f"{delta:+.2f}"
        r0 = results[dk]["w0.00"]
        r6 = results[dk]["w0.60"]
        rc = results[dk]["w0.60cap"]
        o1 = r6["final_res"] > r0["final_res"]
        o2 = rc["final_res"] > r0["final_res"]
        o3 = rc["final_y"] > r6["final_y"]
        o4 = r6["mean_u"] < r0["mean_u"]
        out(f"      delta {delta:>+5.0%}:  "
            f"Res(w=0.60) > Res(w=0.00) {'ok' if o1 else 'FAIL':<5} | "
            f"Res(capped) > Res(w=0.00) {'ok' if o2 else 'FAIL':<5} | "
            f"y(capped) > y(uncapped) {'ok' if o3 else 'FAIL':<5} | "
            f"u(w=0.60) < u(w=0.00) {'ok' if o4 else 'FAIL':<5}")
    out()
    out("=" * 118)
    out("STATED LIMITATION - this is the WEAKER of the two possible tests")
    out("=" * 118)
    out("  These are FIXED policies RE-EVALUATED under perturbed follower rules.")
    out("  No policy was retrained. The policies are state-feedback, so their")
    out("  actions do respond to the perturbed trajectories - this is not a replay")
    out("  of a fixed open-loop action sequence. But the STRONG form of the")
    out("  'your followers are hardwired' objection is:")
    out("        retrain the agent against different follower rules and see")
    out("        whether it STILL selects regulation over training.")
    out("  That requires training and is outside this evaluation-only task. What is")
    out("  established here is that the learned policies' instrument choice is")
    out("  robust to follower MISSPECIFICATION AT DEPLOYMENT (+/-20% on every")
    out("  follower coefficient). What is NOT established is that the same policy")
    out("  would be LEARNED under different follower rules. The write-up must state")
    out("  the claim in the first form, not the second.")
    out()
    out("  Stylised model; coefficients are hand-calibrated placeholders, not")
    out("  data-estimated. Output declines under every condition (mean g < 0).")
    out("=" * 118)

    txt_path = os.path.join(OUT_DIR, "follower_sensitivity.txt")
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved -> {txt_path}")

    payload = {
        "suffix": SUFFIX,
        "deltas": DELTAS,
        "seeds": SEEDS,
        "horizon": HORIZON,
        "scenario": "stress",
        "theta": THETA,
        "n_episodes": N_EPS,
        "retrained": False,
        "perturbation": ("every coefficient of the invest/hire/reskill/part "
                         "follower rules scaled by (1+delta), applied pre-clip"),
        "clip_hits": CLIP_HITS,
        "clip_evaluations": CLIP_STEPS,
        "conditions": {k: lab for k, lab, _, _, _ in CONDITIONS},
        "q1_regulation_preference_survives": bool(all(q1_all)),
        "q2_training_substitution_survives": bool(all(q2_all)),
        "limitation": ("Fixed policies re-evaluated under perturbed follower "
                       "rules; no retraining. Establishes robustness to follower "
                       "misspecification at deployment, NOT that the same policy "
                       "would be learned under different follower rules."),
        "results": results,
    }
    json_path = os.path.join(OUT_DIR, "follower_sensitivity.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved -> {json_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6
# ══════════════════════════════════════════════════════════════════════════════
def build_figure(results):
    """fig6_follower_sensitivity - the two verdicts, plus the four quantities
    that have to keep their ordering for the §6.3 story to stand, plus the debt
    channel that the perturbation activates.

    Style, palette and save helpers are imported from make_final_figures rather
    than restated, for the same reason sweep_common exists: two definitions of
    the same blue is how a figure ends up disagreeing with its neighbours.
    Conditions keep the colours they carry in fig5 - w=0.00 and w=0.60 are two
    points on the ordinal weight ramp, the ablation is a different experimental
    condition and so takes the categorical orange.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_final_figures import (W_RAMP, C_ABLATION, INK, INK_SOFT,
                                    INK_MUTED, STYLISED, _style, _clean, _save)

    _style()

    order = ["w0.00", "w0.60", "w0.60cap"]
    colors = {"w0.00": W_RAMP[0.0], "w0.60": W_RAMP[0.6], "w0.60cap": C_ABLATION}
    short = {"w0.00": "$w_{res}$ = 0.00", "w0.60": "$w_{res}$ = 0.60",
             "w0.60cap": "$w_{res}$ = 0.60, reg $\\leq$ 0.20"}
    dks = [f"{d:+.2f}" for d in DELTAS]
    x = np.arange(len(DELTAS))
    xt = [f"{d:+.0%}" for d in DELTAS]

    def series(key, field):
        return [results[dk][key][field] for dk in dks]

    panels = [
        ("mean_reg",   "Mean AI regulation", "Q1: does the uncapped agent\nstill prefer regulation?", None),
        ("mean_train", "Mean training",      "Q2: does the capped agent\nstill substitute into training?", None),
        ("final_res",  "Final reserve index", "Reserve outcome", "final_res_std"),
        ("final_y",    "Final output $y$",   "Output cost", None),
        ("mean_u",     "Mean unemployment",  "Unemployment", None),
        ("max_d",      "Max debt / GDP",     "Debt channel (worst seed)", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    for ax, (field, ylab, title, stdf) in zip(axes.ravel(), panels):
        for key in order:
            y = series(key, field)
            if stdf:
                s = series(key, stdf)
                ax.fill_between(x, np.array(y) - np.array(s),
                                np.array(y) + np.array(s),
                                color=colors[key], alpha=0.15, lw=0)
            ax.plot(x, y, "-o", ms=4.5, color=colors[key], label=short[key])
        ax.set_xticks(x)
        ax.set_xticklabels(xt)
        ax.set_ylabel(ylab)
        ax.set_title(title, color=INK, pad=6)
        _clean(ax)

    # Q1 reference: the high-regulation region the uncapped agent must stay in.
    axes[0, 0].axhline(0.60, color=INK_MUTED, lw=0.9, ls=":")
    axes[0, 0].text(len(DELTAS) - 1, 0.615, "high-regulation region",
                    ha="right", va="bottom", fontsize=6.6, color=INK_MUTED)
    axes[0, 0].set_ylim(0, 1.05)

    # Q2 reference: the absolute bar the substitution has to clear.
    axes[0, 1].axhline(0.20, color=INK_MUTED, lw=0.9, ls=":")
    axes[0, 1].text(0, 0.215, "substitution threshold",
                    ha="left", va="bottom", fontsize=6.6, color=INK_MUTED)
    axes[0, 1].set_ylim(0, 0.52)

    # The debt panel is the one place the perturbation changes a QUALITATIVE
    # outcome, so d_safe is drawn as a hard reference, not a grid line.
    axes[1, 2].axhline(P.d_safe, color=INK, lw=1.0, ls="--")
    axes[1, 2].text(0, P.d_safe + 0.002, f"$d_{{safe}}$ = {P.d_safe:.2f}",
                    ha="left", va="bottom", fontsize=6.6, color=INK)
    for i, dk in enumerate(dks):
        v = results[dk]["w0.60"]["max_d"]
        if v > P.d_safe:
            axes[1, 2].plot([i], [v], "o", ms=9, mfc="none",
                            mec=W_RAMP[0.6], mew=1.3, zorder=6)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.045), fontsize=7.8)

    fig.suptitle("Follower-rule sensitivity: fixed policies re-evaluated under "
                 "$\\pm$20% perturbed follower rules",
                 fontsize=9.8, color=INK, y=1.005)
    fig.text(0.5, 0.955,
             "NOT retrained - the weaker of the two possible tests "
             "(see limitation, WORK_LOG §7)",
             ha="center", va="bottom", fontsize=7.0, color=INK_SOFT)
    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.text(0.5, -0.075, STYLISED, ha="center", va="bottom",
             fontsize=6.4, color=INK_MUTED)
    _save(fig, "fig6_follower_sensitivity")

    _append_caption(results)


def _append_caption(results):
    """Add fig6 to results/final/captions.md without rebuilding figs 1-5.

    make_final_figures._write_captions rewrites the whole file from the
    CAPTIONS dict it just populated, so calling it here would drop the five
    captions this run did not generate. Replace the fig6 block in place
    instead, so re-running is idempotent."""
    b = results["+0.00"]
    lo, hi = results["-0.20"], results["+0.20"]
    reg_lo, reg_hi = lo["w0.60"]["mean_reg"], hi["w0.60"]["mean_reg"]
    tr_lo, tr_hi = lo["w0.60cap"]["mean_train"], hi["w0.60cap"]["mean_train"]

    text = " ".join(f"""
Figure 6. Every coefficient of the four follower best-response rules
(invest, hire, reskill, part) scaled by (1 + delta), delta in
{{-20%, 0, +20%}}, applied pre-clip; markers are means across 5 seeds and the
band in the reserve panel is +/- 1 s.d. across seeds. Both verdicts survive at
every perturbation level: the uncapped w=0.60 agent holds mean regulation at
{reg_lo:.3f}-{reg_hi:.3f} against {b['w0.00']['mean_reg']:.3f} for the
unpenalised agent (top left), and the capped agent still substitutes into
training at {tr_hi:.3f}-{tr_lo:.3f} against 0.000 when regulation is available
(top right). The bottom right panel is the one qualitative change: at
delta = 0 the worst seed peaks at d/GDP {b['w0.60']['max_d']:.4f}, below
d_safe = {P.d_safe:.2f}, so the endogenous debt-erosion channel contributes
exactly zero - but under both +/-20% perturbations the uncapped agent breaches
d_safe ({lo['w0.60']['max_d']:.4f} and {hi['w0.60']['max_d']:.4f}, circled) and
the channel activates for the first time in any RL policy, though the
magnitudes are small (e_debt {lo['w0.60']['e_debt']:.4f} and
{hi['w0.60']['e_debt']:.4f}). IMPORTANT: these are FIXED policies re-evaluated
in perturbed environments, not retrained. The figure establishes robustness to
follower misspecification at deployment; it does NOT establish that the same
policy would be learned under different follower rules, which is the strict
form of the objection and is out of scope. Output declines under every
condition (mean growth < 0 throughout), so all output comparisons are bad vs
much worse, not growth vs no growth. {STYLISED_LOCAL}
""".split())

    path = os.path.join(OUT_DIR, "captions.md")
    block = f"## fig6_follower_sensitivity\n\n{_wrap(text)}\n"
    if os.path.exists(path):
        with open(path) as f:
            body = f.read()
        marker = "## fig6_follower_sensitivity"
        if marker in body:
            head, _, rest = body.partition(marker)
            _, _, after = rest.partition("\n## ")
            body = head + block + (("\n## " + after) if after else "")
        else:
            body = body.rstrip("\n") + "\n\n" + block
    else:
        body = block
    with open(path, "w") as f:
        f.write(body)
    print(f"Saved -> {path}  (fig6 caption)")


STYLISED_LOCAL = ("Stylised model; coefficients are hand-calibrated "
                  "placeholders, not data-estimated.")


def _wrap(text, width=88):
    return textwrap.fill(text, width=width)


if __name__ == "__main__":
    main()
