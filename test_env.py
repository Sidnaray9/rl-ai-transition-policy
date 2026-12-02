"""
test_env.py
--------------------------------------------------------------------
Unit tests for the AI-transition environment.

Each test isolates ONE mechanism and checks it moves in the intended
direction (per the design doc, Section 5). These are direction-of-effect
and sanity tests, not numerical-accuracy tests: the coefficients are
stylised placeholders, so I verify the SIGN and the QUALITATIVE behaviour,
not exact magnitudes.

Run:  python -m pytest test_env.py -v
  or: python test_env.py   (falls back to a plain runner)
"""

import numpy as np
from ai_transition_env import (AITransitionEnv, State, Params, rule_based_policy,
                               params_calibration_A, params_calibration_B)


# helper: a neutral government action
def neutral_action(tax=0.3, train=0.3, transfer=0.3, reg=0.3):
    return {"tax": tax, "train": train, "transfer": transfer, "reg": reg}


# ----------------------------------------------------------------------
# 1. AI ADOPTION: rises with low regulation, saturates below 1
# ----------------------------------------------------------------------
def test_ai_adoption_rises_when_regulation_low():
    env = AITransitionEnv(seed=0)
    env.s = State(A=0.20)
    env.step(neutral_action(reg=0.0), shock=0.0)
    assert env.s.A > 0.20, "AI adoption should rise when regulation is low"


def test_ai_adoption_suppressed_by_regulation():
    env_lo = AITransitionEnv(seed=0); env_lo.s = State(A=0.20)
    env_hi = AITransitionEnv(seed=0); env_hi.s = State(A=0.20)
    env_lo.step(neutral_action(reg=0.0), shock=0.0)
    env_hi.step(neutral_action(reg=1.0), shock=0.0)
    assert env_lo.s.A > env_hi.s.A, "Higher regulation should slow AI adoption"


def test_ai_adoption_saturates():
    env = AITransitionEnv(seed=0)
    env.s = State(A=0.999)
    env.step(neutral_action(reg=0.0), shock=0.0)
    assert env.s.A <= 1.0, "AI adoption must never exceed 1 (saturation)"


# ----------------------------------------------------------------------
# 2. SKILLS: rise with training, decay without it
# ----------------------------------------------------------------------
def test_skills_rise_with_training():
    env = AITransitionEnv(seed=0)
    env.s = State(S=0.50)
    env.step(neutral_action(train=1.0), shock=0.0)
    assert env.s.S > 0.50, "Skills should rise with high training"


def test_skills_decay_without_training():
    env = AITransitionEnv(seed=0)
    env.s = State(S=0.50, u=0.0)   # u=0 so reskill term is minimal
    env.step(neutral_action(train=0.0), shock=0.0)
    assert env.s.S < 0.50, "Skills should decay with no training and no reskill pressure"


# ----------------------------------------------------------------------
# 3. UNEMPLOYMENT: mean-reverts toward natural rate; shock pushes up
# ----------------------------------------------------------------------
def test_unemployment_reverts_upward_from_low():
    env = AITransitionEnv(seed=0)
    env.s = State(u=0.02)   # start below natural rate
    env.step(neutral_action(), shock=0.0)
    assert env.s.u > 0.02, "Unemployment should rise back toward the natural rate from a low start"


def test_unemployment_reverts_downward_from_high():
    env = AITransitionEnv(seed=0)
    env.s = State(u=0.20)   # start well above natural rate
    env.step(neutral_action(), shock=0.0)
    assert env.s.u < 0.20, "Unemployment should fall back toward the natural rate from a high start"


def test_shock_raises_unemployment():
    env_calm = AITransitionEnv(seed=0); env_calm.s = State(u=0.055)
    env_shk = AITransitionEnv(seed=0); env_shk.s = State(u=0.055)
    env_calm.step(neutral_action(), shock=0.0)
    env_shk.step(neutral_action(), shock=1.0)
    assert env_shk.s.u > env_calm.s.u, "A shock should push unemployment higher"


def test_unemployment_stays_in_bounds():
    env = AITransitionEnv(seed=0)
    for _ in range(200):
        env.step(rule_based_policy(env.s), shock=0.5)
    assert 0.0 <= env.s.u <= 0.40, "Unemployment must stay within [0, 40%]"


# ----------------------------------------------------------------------
# 4. DEBT & BORROWING COST
# ----------------------------------------------------------------------
def test_borrowing_cost_rises_with_debt():
    env_lo = AITransitionEnv(seed=0); env_lo.s = State(d=0.8, Res=0.9)
    env_hi = AITransitionEnv(seed=0); env_hi.s = State(d=2.0, Res=0.9)
    env_lo.step(neutral_action(), shock=0.0)
    env_hi.step(neutral_action(), shock=0.0)
    assert env_hi.s.r > env_lo.s.r, "Higher debt should raise borrowing cost"


def test_borrowing_cost_falls_with_reserve_advantage():
    env_lo = AITransitionEnv(seed=0); env_lo.s = State(d=1.2, Res=0.2)
    env_hi = AITransitionEnv(seed=0); env_hi.s = State(d=1.2, Res=0.95)
    env_lo.step(neutral_action(), shock=0.0)
    env_hi.step(neutral_action(), shock=0.0)
    assert env_hi.s.r < env_lo.s.r, "Higher reserve advantage should lower borrowing cost"


def test_high_spending_raises_debt():
    env_low = AITransitionEnv(seed=0); env_low.s = State(d=1.0)
    env_high = AITransitionEnv(seed=0); env_high.s = State(d=1.0)
    env_low.step(neutral_action(train=0.0, transfer=0.0, tax=1.0), shock=0.0)
    env_high.step(neutral_action(train=1.0, transfer=1.0, tax=0.0), shock=0.0)
    assert env_high.s.d > env_low.s.d, "High spending + low tax should raise debt vs austerity"


# ----------------------------------------------------------------------
# 5. RESERVE ADVANTAGE (the novel endogenous loop)
# ----------------------------------------------------------------------
def test_reserve_stable_when_debt_low_and_calm():
    env = AITransitionEnv(seed=0)
    env.s = State(d=1.0, Res=0.90, u=0.05)
    env.step(neutral_action(), shock=0.0)
    assert abs(env.s.Res - 0.90) < 1e-9, "Reserve advantage should NOT erode in calm, low-debt conditions"


def test_reserve_erodes_under_high_debt():
    env = AITransitionEnv(seed=0)
    env.s = State(d=2.0, Res=0.90, u=0.05)   # debt well above d_safe
    env.step(neutral_action(), shock=0.0)
    assert env.s.Res < 0.90, "Reserve advantage should erode when debt exceeds the safe threshold"


def test_reserve_erodes_under_shock():
    env = AITransitionEnv(seed=0)
    env.s = State(d=1.0, Res=0.90, u=0.05)
    env.step(neutral_action(), shock=1.0)
    assert env.s.Res < 0.90, "Reserve advantage should erode under a severe shock"


def test_tipping_point_accelerates_erosion():
    p = Params()
    # same excess-debt erosion pressure, one above and one below theta
    env_above = AITransitionEnv(seed=0); env_above.s = State(d=2.0, Res=p.theta + 0.05, u=0.05)
    env_below = AITransitionEnv(seed=0); env_below.s = State(d=2.0, Res=p.theta - 0.05, u=0.05)
    r0_above = env_above.s.Res; r0_below = env_below.s.Res
    env_above.step(neutral_action(), shock=0.0)
    env_below.step(neutral_action(), shock=0.0)
    drop_above = r0_above - env_above.s.Res
    drop_below = r0_below - env_below.s.Res
    assert drop_below > drop_above, "Erosion should be faster below the tipping threshold theta"


def test_doom_loop_can_trigger():
    """End-to-end: under sustained stress the reserve collapses and debt spirals."""
    env = AITransitionEnv(seed=0)
    for t in range(80):
        shock = 0.6 if (20 <= t < 30 or 50 <= t < 62) else 0.05
        env.step(rule_based_policy(env.s), shock=shock)
    assert env.s.Res < 0.30, "Doom loop should collapse reserve advantage under sustained stress"
    assert env.s.d > 1.5, "Doom loop should spiral debt upward under sustained stress"


# ----------------------------------------------------------------------
# 6. CALIBRATION B DESIGN CONSTRAINTS (added Step 4)
#
# These are not mechanism tests. They are REGRESSION GUARDS on the property
# that motivated the recalibration: the tipping point must be decided by
# policy, not by arithmetic. If someone later re-tunes eps2, d_safe or the
# shock path back into the degenerate regime, these fail loudly.
# See WORK_LOG.md §Step 4 (Calibration A vs Calibration B).
# ----------------------------------------------------------------------
STRESS_SHOCKS = [0.6 if (20 <= t < 30 or 50 <= t < 62) else 0.05 for t in range(80)]


def test_calibration_A_preset_is_preserved():
    """Steps 1-3 must stay reproducible."""
    a = params_calibration_A()
    assert a.eps2 == 0.030 and a.d_safe == 1.50, \
        "Calibration A preset must keep eps2=0.030, d_safe=1.50"


def test_tipping_is_not_preordained_by_exogenous_erosion():
    """THE core guard. Every term of the erosion law is non-negative, so Res is
    monotonically non-increasing. If eps2 * sum(shock) alone exceeded the
    Res(0) - theta buffer, tipping would be guaranteed under EVERY policy and
    the doom loop would be a tautology (this is what Calibration A did)."""
    p = params_calibration_B()
    exogenous = p.eps2 * sum(STRESS_SHOCKS)
    buffer = State().Res - p.theta
    assert exogenous < buffer, (
        f"Exogenous erosion {exogenous:.4f} >= buffer {buffer:.4f}: tipping is "
        f"preordained regardless of policy - the doom loop is true by construction")


def test_exogenous_erosion_still_brings_system_near_threshold():
    """The other half: stress must still be a real threat. If exogenous erosion
    were tiny, the reserve constraint would never bind and the problem would be
    trivial in the opposite direction."""
    p = params_calibration_B()
    exogenous = p.eps2 * sum(STRESS_SHOCKS)
    buffer = State().Res - p.theta
    assert exogenous > 0.6 * buffer, (
        f"Exogenous erosion {exogenous:.4f} uses only "
        f"{exogenous/buffer:.0%} of the buffer - stress is not a meaningful threat")


def test_debt_erosion_channel_is_live_in_the_reachable_debt_range():
    """Under Calibration A, d_safe=1.50 sat above any debt level a learned
    policy ever reached, so eps1*max(0, d - d_safe) was identically zero in all
    19 trained policies. d_safe must sit inside the reachable range."""
    p = params_calibration_B()
    assert p.d_safe < 1.30, \
        f"d_safe={p.d_safe} is above the debt range learned policies occupy"
    env = AITransitionEnv(params=p, seed=0)
    env.s = State(d=1.20, Res=0.90, u=0.05)
    env.step(neutral_action(), shock=0.0)
    assert env.s.Res < 0.90, \
        "Debt of 120% of GDP should erode the reserve under Calibration B"


def test_debt_erosion_binds_before_the_reward_debt_cap():
    """d_safe must bind BEFORE the reward's own debt cap (D_CAP=1.20), otherwise
    the reserve constraint tells the agent nothing the debt penalty did not."""
    try:
        from gym_env import D_CAP
    except ImportError:
        return
    assert params_calibration_B().d_safe < D_CAP, (
        "d_safe must be tighter than D_CAP, else the reserve channel is "
        "redundant with the existing debt penalty")


def _simulate(policy_fn, params, shocks):
    env = AITransitionEnv(params=params, seed=0)
    env.reset()
    for t, sh in enumerate(shocks):
        env.step(policy_fn(env.s), shock=sh)
    return env.s


def _prudent(s):
    return {"tax": float(np.clip(0.25 + 2.5 * (s.d - 1.0), 0, 1)),
            "train": float(np.clip(0.15 + 3.0 * (s.u - 0.05), 0, 0.5)),
            "transfer": 0.0, "reg": 0.25}


def _imprudent(s):
    return {"tax": float(np.clip(0.20 + 1.0 * (s.d - 1.0), 0, 1)),
            "train": float(np.clip(0.35 + 4.0 * (s.u - 0.05), 0, 1)),
            "transfer": float(np.clip(0.15 + 4.0 * (s.u - 0.05), 0, 1)),
            "reg": 0.25}


def test_prudent_policy_defends_the_reserve_under_stress():
    p = params_calibration_B()
    s = _simulate(_prudent, p, STRESS_SHOCKS)
    assert s.Res > p.theta, (
        f"A prudent policy must be able to hold Res above theta under stress "
        f"(got {s.Res:.3f} <= {p.theta})")


def test_imprudent_policy_loses_the_reserve_under_stress():
    p = params_calibration_B()
    s = _simulate(_imprudent, p, STRESS_SHOCKS)
    assert s.Res < p.theta, (
        f"A high-spending deficit-financed policy must cross theta under stress "
        f"(got {s.Res:.3f}); otherwise the constraint never binds")


def test_both_policies_are_stable_in_calm():
    """The prudent/imprudent split must come from the STRESS interaction, not
    from the imprudent policy simply being broken."""
    p = params_calibration_B()
    calm = [0.0] * 80
    for name, pol in [("prudent", _prudent), ("imprudent", _imprudent)]:
        s = _simulate(pol, p, calm)
        assert s.Res > 0.85, \
            f"{name} policy should hold the reserve in calm (got {s.Res:.3f})"


def test_labour_instruments_are_not_strictly_dominated():
    """Under Calibration A every trained policy chose train=transfer=0.000
    exactly, because w_policy_cost=0.3 priced the labour instruments out. The
    reward must make training worth using when unemployment is elevated."""
    try:
        from gym_env import GovernmentGymEnv
    except ImportError:
        return

    def episode_return(train):
        env = GovernmentGymEnv(scenario="stress", seed=0)
        env.reset()
        total, done = 0.0, False
        act = np.array([0.1, train, 0.0, 0.2], dtype=np.float32)
        while not done:
            _, r, term, trunc, _ = env.step(act)
            total += r
            done = term or trunc
        return total

    assert episode_return(0.2) > episode_return(0.0), (
        "Training must beat zero-training under the calibrated reward, "
        "otherwise the labour instruments are dead weight in the action space")


# ----------------------------------------------------------------------
# plain runner (so it works without pytest installed)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
