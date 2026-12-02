"""
ai_transition_env.py
--------------------------------------------------------------------
MSc Dissertation - environment SKELETON (no RL yet).

Purpose of this file:
  1. A minimal, interpretable macro environment with the intended mechanisms.
  2. A no-learning sanity simulation under a FIXED rule-based policy.
  3. A demonstration that the ENDOGENOUS reserve-advantage loop can trigger
     a self-reinforcing debt spiral ("doom loop") under stress.

This is deliberately stylised. Coefficients are placeholders to be pinned
during calibration (Weeks 1-2). It is NOT the final model - it is the Week 0
scaffold that proves the core mechanism behaves as intended.

Author: Siddharth Narayanan
"""

import numpy as np
from dataclasses import dataclass, field


# ----------------------------------------------------------------------
# State container
# ----------------------------------------------------------------------
@dataclass
class State:
    u: float = 0.05      # unemployment rate
    y: float = 1.00      # output index (normalised)
    g: float = 0.02      # output growth
    d: float = 1.00      # debt-to-GDP (1.0 = 100%)
    r: float = 0.03      # borrowing cost (effective rate)
    A: float = 0.20      # AI adoption intensity [0,1]
    S: float = 0.50      # workforce skill [0,1]
    Res: float = 0.90    # reserve advantage index [0,1]  (1 = full privilege)

    def as_vec(self):
        return np.array([self.u, self.y, self.g, self.d,
                         self.r, self.A, self.S, self.Res])


# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------
@dataclass
class Params:
    # placeholder coefficients - TO BE CALIBRATED (v0.3 = "Calibration B", see below)
    #
    # ══ FLAGGED CHANGE: CALIBRATION A -> CALIBRATION B (Step 4) ══════════════
    # Two reserve-block coefficients were re-set after the Step 3 diagnosis
    # showed the "structural doom loop" finding was TRUE BY CONSTRUCTION:
    #     eps2   0.030 -> 0.020    (see note at eps2)
    #     d_safe 1.50  -> 1.05     (see note at d_safe)
    # Nothing else changed: no mechanism, no functional form, no other
    # coefficient. Calibration A is preserved exactly via params_calibration_A()
    # below, so every Step 1-3 result remains reproducible.
    # Full justification + verification: WORK_LOG.md §Step 4.
    # ════════════════════════════════════════════════════════════════════════
    alpha: float = 0.15   # AI adoption from investment
    beta: float = 0.10    # AI adoption friction from regulation
    gamma: float = 0.12   # skill gain from training+reskilling
    delta: float = 0.04   # skill decay
    lam: float = 0.40     # unemployment from (AI outpacing skill)
    mu: float = 0.20      # hiring contribution to labour strength
    nu: float = 0.08      # participation contribution to labour strength
    # --- labour mean-reversion (v0.2 fix for floor-saturation) ---
    u_natural: float = 0.055  # natural / structural unemployment rate (~5.5%)
    rho: float = 0.25         # speed of reversion toward the attractor
    kappa: float = 0.04       # how much labour strength lowers the attractor
    shock_u: float = 0.015    # unemployment bump per unit shock
    # --- debt block: quarterly interest/growth, small deficits ---
    r_base: float = 0.020 # base rate component (annualised)
    phi: float = 0.020    # borrowing cost sensitivity to debt (per unit d)
    psi: float = 0.012    # borrowing cost relief from reserve advantage (per unit Res)
    primary_balance: float = 0.010  # baseline primary SURPLUS that stabilises debt in calm times
    # --- reserve block: NO erosion in calm conditions; stress/debt must earn it ---
    # d_safe (CAL-B: 1.50 -> 1.05). At 1.50 the endogenous debt-erosion channel
    # was DEAD: no learned policy in any Step 1-3 experiment ever pushed d above
    # 1.30, so eps1*max(0, d - d_safe) was identically zero in all 19 trained
    # policies (verified, verify_calibration_A.py). At 1.05 the channel is live
    # in the debt range policies actually occupy, and - importantly - it binds
    # BEFORE the reward's own debt cap (D_CAP = 1.20 in gym_env.py), so the
    # reserve constraint carries information the debt penalty does not.
    d_safe: float = 1.05
    eps1: float = 0.060   # reserve erosion from excess debt (per unit over d_safe)
    # eps2 (CAL-B: 0.030 -> 0.020). At 0.030 the purely EXOGENOUS erosion over a
    # stress episode was eps2 * sum(shock_t) = 0.030 * 16.1 = 0.483, which alone
    # exceeds the Res(0) - theta buffer of 0.90 - 0.50 = 0.40. Because every term
    # of the erosion law is non-negative, Res is monotonically non-increasing, so
    # tipping was GUARANTEED under every possible policy - the doom loop was an
    # arithmetic identity, not a finding. At 0.020 exogenous erosion is
    # 0.020 * 16.1 = 0.322 < 0.40: shocks carry the system NEAR the threshold and
    # the policy-dependent channels (debt, unemployment) decide the crossing.
    eps2: float = 0.020
    drift: float = 0.0    # baseline drift OFF in calm regime
    theta: float = 0.50   # tipping threshold for accelerated erosion
    tip_mult: float = 2.5 # erosion multiplier past the tipping point


# ----------------------------------------------------------------------
# Calibration presets. Calibration A reproduces Steps 1-3 exactly.
# ----------------------------------------------------------------------
def params_calibration_A() -> Params:
    """The original coefficients used for Steps 1-3 (WORK_LOG.md).
    Retained verbatim so all Calibration-A results stay reproducible."""
    return Params(eps2=0.030, d_safe=1.50)


def params_calibration_B() -> Params:
    """Current defaults (Step 4 onwards). Identical to Params()."""
    return Params()


class AITransitionEnv:
    """Stylised discrete-time macro environment. Quarterly steps."""

    def __init__(self, params: Params = None, seed: int = 0):
        self.p = params or Params()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.s = State()
        self.t = 0
        return self.s.as_vec()

    def step(self, gov_action, shock=0.0):
        """
        gov_action: dict with keys tax, train, transfer, reg in [0,1]
        shock: scalar in [0,1] severity this quarter (exogenous regime)
        Followers (firms, labour) are simple best-responders for now.
        """
        p, s = self.p, self.s

        # --- follower best-responses (placeholder heuristics) -----------
        # firms invest more when adoption is profitable and regulation low
        invest = np.clip(0.6 * (1 - gov_action["reg"]) * (1 - s.A) + 0.2, 0, 1)
        hire = np.clip(0.5 * s.g + 0.4 * (1 - s.u), 0, 1)
        # labour reskills more when unemployment risk is high
        reskill = np.clip(0.5 * s.u + 0.3 * gov_action["train"], 0, 1)
        part = np.clip(0.7 - 0.5 * gov_action["transfer"], 0, 1)

        # --- transition dynamics ---------------------------------------
        A_next = np.clip(s.A + p.alpha * invest * (1 - s.A)
                         - p.beta * gov_action["reg"] * s.A, 0, 1)
        S_next = np.clip(s.S + p.gamma * (gov_action["train"] + reskill) * (1 - s.S)
                         - p.delta * s.S, 0, 1)

        dA = A_next - s.A
        dS = S_next - s.S
        # Unemployment mean-reverts toward a natural rate. Displacement pressure
        # (AI outpacing skill) and shocks push it UP; hiring/participation strength
        # speed the pull back toward (a slightly lower) equilibrium. No unbounded
        # one-way drain -> no saturation at the floor.
        labour_strength = p.mu * hire + p.nu * part           # in [~0.1, ~0.4]
        u_target = p.u_natural - p.kappa * labour_strength    # effective attractor
        displacement = p.lam * max(0.0, dA - dS) + p.shock_u * shock
        u_next = s.u + p.rho * (u_target - s.u) + displacement
        u_next = float(np.clip(u_next, 0.005, 0.40))

        productivity = 0.04 * A_next * S_next
        drag = 0.03 * gov_action["tax"] + 0.02 * gov_action["reg"]
        g_next = productivity - drag - 0.06 * shock
        y_next = s.y * (1 + g_next)

        # debt: quarterly (r - g) applied as a quarter of the annual gap,
        # plus policy deficit offset by a baseline primary balance.
        policy_deficit = (0.012 * gov_action["train"] + 0.015 * gov_action["transfer"]
                          - 0.020 * gov_action["tax"])
        primary = policy_deficit - p.primary_balance
        d_next = s.d * (1 + 0.25 * (s.r - g_next)) + primary
        d_next = float(np.clip(d_next, 0.3, 5.0))   # clip to keep numbers interpretable

        # borrowing cost (annualised): base + debt premium - reserve relief + shock
        # d native unit: 1.0 = 100% GDP. Res native unit: 0..1.
        r_next = (p.r_base + p.phi * s.d - p.psi * s.Res + 0.015 * shock)
        r_next = float(np.clip(r_next, 0.0, 0.20))

        # --- THE ENDOGENOUS RESERVE LOOP (the novel piece) -------------
        instability = shock + max(0.0, s.u - 0.06)
        erosion = (p.eps1 * max(0.0, s.d - p.d_safe)
                   + p.eps2 * instability + p.drift)
        if s.Res < p.theta:               # tipping point: erosion accelerates
            erosion *= p.tip_mult
        Res_next = float(np.clip(s.Res - erosion, 0.0, 1.0))

        # --- commit new state ------------------------------------------
        self.s = State(u=u_next, y=y_next, g=g_next, d=d_next,
                       r=r_next, A=A_next, S=S_next, Res=Res_next)
        self.t += 1
        return self.s.as_vec()


# ----------------------------------------------------------------------
# A simple rule-based "Keynesian-style" stabilisation policy (baseline)
# ----------------------------------------------------------------------
def rule_based_policy(s: State):
    """Counter-cyclical: spend more on training/transfers when unemployment high."""
    return {
        "tax":      float(np.clip(0.3 + 0.5 * (s.d - 1.0), 0, 1)),   # tax up as debt rises
        "train":    float(np.clip(0.4 + 2.0 * (s.u - 0.05), 0, 1)),  # train up when u high
        "transfer": float(np.clip(0.3 + 2.0 * (s.u - 0.05), 0, 1)),  # transfers up when u high
        "reg":      0.3,
    }


# ----------------------------------------------------------------------
# Sanity simulation: stable regime vs stress regime (doom loop)
# ----------------------------------------------------------------------
def run(scenario="stable", horizon=80, seed=0):
    env = AITransitionEnv(seed=seed)
    s0 = env.reset()
    hist = {k: [] for k in
            ["u", "y", "g", "d", "r", "A", "S", "Res"]}

    for t in range(horizon):
        s = env.s
        for k in hist:
            hist[k].append(getattr(s, k))

        # scenario defines the shock path
        if scenario == "stable":
            shock = 0.0
        elif scenario == "stress":
            # periodic shocks + a sustained de-dollarisation pressure phase
            shock = 0.6 if (20 <= t < 30 or 50 <= t < 62) else 0.05

        action = rule_based_policy(s)
        env.step(action, shock=shock)

    return hist


if __name__ == "__main__":
    for scen in ["stable", "stress"]:
        h = run(scen)
        print(f"\n=== Scenario: {scen} ===")
        print(f"  final unemployment : {h['u'][-1]*100:5.1f}%")
        print(f"  final debt-to-GDP  : {h['d'][-1]*100:5.0f}%")
        print(f"  final borrowing r  : {h['r'][-1]*100:5.2f}%")
        print(f"  final reserve adv. : {h['Res'][-1]:5.2f}")
        # detect doom loop: reserve advantage collapses while debt explodes
        if h["Res"][-1] < 0.3 and h["d"][-1] > h["d"][0] * 1.5:
            print("  >> DOOM LOOP TRIGGERED: reserve collapse + debt spiral")
        else:
            print("  >> stable / contained")
