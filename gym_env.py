"""
gym_env.py
--------------------------------------------------------------------
Gymnasium wrapper around AITransitionEnv so Stable-Baselines3 (PPO) can
train the GOVERNMENT agent.

What this file does (and does NOT do):
  - It ADAPTS the core simulator (ai_transition_env.py) to the Gym standard.
    The economics live in ai_transition_env.py and are untouched.
  - It IMPLEMENTS the government reward (design doc Section 6) in code for the
    first time. Until now the government followed a fixed rulebook with no reward.
  - Firms and labour remain best-responding followers (handled inside the core
    env's step). Only the government is the RL learner. This is the Stackelberg
    design: government = leader, followers best-respond.

Gym contract we satisfy:
  - observation_space: the 8 state variables, as a Box.
  - action_space: the 4 government levers (tax, train, transfer, reg), each in [0,1].
  - reset() -> (obs, info)
  - step(action) -> (obs, reward, terminated, truncated, info)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ai_transition_env import AITransitionEnv, State


# ----------------------------------------------------------------------
# Reward weights (design doc Section 6). Exposed as a dict so reward-weight
# SENSITIVITY ANALYSIS is trivial: pass a different dict to the constructor.
# ----------------------------------------------------------------------
DEFAULT_REWARD_WEIGHTS = {
    "w_unemployment": 1.0,   # penalise unemployment above target
    "w_growth":       0.5,   # penalise deviation of growth from target
    "w_debt":         0.8,   # penalise debt above the cap
    "w_borrow":       0.6,   # penalise high borrowing cost
    # ── FLAGGED CHANGE: Calibration A -> B (Step 4) ───────────────────────
    # w_policy_cost 0.3 -> 0.02. At 0.3 the labour instruments were priced out
    # of the action set entirely: every trained policy in Steps 1-3 chose
    # train = transfer = 0.000 exactly. The cause is a UNITS mismatch, not a
    # preference - actions live in [0,1] while the unemployment penalty is
    # w_unemployment * (u - 0.05) with u-gaps of order 0.03. So a unit of
    # spending cost 0.3 while the entire unemployment penalty it could offset
    # was worth ~0.03. Verified by constant-policy sweep
    # (verify_calibration_A.py, CLAIM 3): training remains a strictly dominated
    # corner solution at 0.30, 0.10 AND 0.05; it only acquires an interior
    # optimum below ~0.03. At 0.02 the reward-optimal constant policy trains at
    # 0.2 and excess spending is still penalised - spending becomes a genuine
    # trade-off rather than a dominated action.
    "w_policy_cost":  0.02,  # penalise excessive spending (train + transfer)
    # ── Step 3 addition (reward sensitivity analysis) ──────────────────────
    # Direct reserve-deficit penalty: w_reserve * (1 - Res_t) added to the
    # penalty sum each step. Default 0.0 preserves all prior results exactly.
    # See WORK_LOG.md §Step 3 for the sweep design, weight rationale, and
    # the deliberate flagging of this as the ONE reward change.
    "w_reserve":      0.0,
}

# Calibration-A reward weights, retained so Steps 1-3 stay reproducible.
CALIBRATION_A_REWARD_WEIGHTS = dict(DEFAULT_REWARD_WEIGHTS, w_policy_cost=0.3)

# Targets / caps used inside the reward
U_TARGET = 0.05    # 5% unemployment is "fine"; above this is penalised
G_TARGET = 0.005   # mild positive quarterly growth target
D_CAP    = 1.20    # debt above 120% of GDP starts being penalised


class GovernmentGymEnv(gym.Env):
    """Gym environment where the agent is the GOVERNMENT."""

    metadata = {"render_modes": []}

    def __init__(self, scenario="stable", horizon=80, seed=0,
                 reward_weights=None, params=None):
        super().__init__()
        self.scenario = scenario
        self.horizon = horizon
        self._seed = seed
        self.w = reward_weights or DEFAULT_REWARD_WEIGHTS
        # params=None -> current defaults (Calibration B). Pass
        # params_calibration_A() to reproduce Steps 1-3.
        self.params = params

        self.core = AITransitionEnv(params=self.params, seed=seed)

        # --- action space: 4 government levers, each in [0,1] ---
        self.action_space = spaces.Box(low=0.0, high=1.0,
                                       shape=(4,), dtype=np.float32)

        # --- observation space: the 8 state variables ---
        # Generous bounds so values never fall outside the declared space.
        low  = np.array([0.0, 0.0, -0.5, 0.0,  0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 100.0, 0.5, 5.0, 0.5, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    # ------------------------------------------------------------------
    def _shock_at(self, t):
        """Scenario defines the external shock path (the ONLY thing that
        differs between 'stable' and 'stress')."""
        if self.scenario == "stable":
            return 0.0
        if self.scenario == "stress":
            return 0.6 if (20 <= t < 30 or 50 <= t < 62) else 0.05
        return 0.0

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.core = AITransitionEnv(params=self.params,
                                    seed=self._seed if seed is None else seed)
        obs = self.core.reset().astype(np.float32)
        return obs, {}

    # ------------------------------------------------------------------
    def _reward(self, s: State):
        """Government reward (design doc Section 6).
        Higher is better. Built as the NEGATIVE of a weighted penalty sum, so
        the agent maximises by keeping unemployment, debt, borrowing cost, and
        policy cost low while keeping growth near target."""
        w = self.w
        pen_u      = w["w_unemployment"] * max(0.0, s.u - U_TARGET)
        pen_g      = w["w_growth"]       * abs(s.g - G_TARGET)
        pen_d      = w["w_debt"]         * max(0.0, s.d - D_CAP)
        pen_r      = w["w_borrow"]       * s.r
        pen_cost   = w["w_policy_cost"]  * (self._last_train + self._last_transfer)
        # Step 3: direct reserve-deficit penalty (0.0 by default - backward compatible).
        pen_res    = w.get("w_reserve", 0.0) * (1.0 - s.Res)
        return -(pen_u + pen_g + pen_d + pen_r + pen_cost + pen_res)

    # ------------------------------------------------------------------
    def step(self, action):
        # map the raw action vector to the government action dict
        a = np.clip(action, 0.0, 1.0)
        gov_action = {"tax": float(a[0]), "train": float(a[1]),
                      "transfer": float(a[2]), "reg": float(a[3])}
        self._last_train = gov_action["train"]
        self._last_transfer = gov_action["transfer"]

        shock = self._shock_at(self.core.t)
        obs = self.core.step(gov_action, shock=shock).astype(np.float32)

        reward = self._reward(self.core.s)

        terminated = False               # no early-failure termination for now
        truncated = self.core.t >= self.horizon
        info = {"shock": shock, "debt": self.core.s.d,
                "unemployment": self.core.s.u, "reserve": self.core.s.Res}
        return obs, reward, terminated, truncated, info
