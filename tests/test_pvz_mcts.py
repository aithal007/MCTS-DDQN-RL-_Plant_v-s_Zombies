"""Tests for PvZ-RL 316-action MDP, DuelingDDQN + MCTS, reward shaping, and vectorized execution."""

from __future__ import annotations

import numpy as np
import torch

from pvz_rl.mcts.mcts import MCTS, ParallelMCTSRunner
from pvz_rl.mcts.networks import DuelingDDQN, PvZDualNet
from pvz_rl.mcts.simulator_wrapper import SimulatorWrapper
from pvz_rl.rewards.reward_shaping import RewardConfig, RewardScheme, RewardShaperWrapper
from pvz_rl.sim.constants import COLS, NUM_PLANT_TYPES, ROWS, PLANT_STATS, PlantType
from pvz_rl.sim.env import PvZSimEnv
from pvz_rl.sim.game import PvZEngine


def _legacy_action_mask(state) -> np.ndarray:
    plant_types = [pt for pt in PlantType if pt != PlantType.NONE]
    mask = np.zeros(1 + NUM_PLANT_TYPES * ROWS * COLS, dtype=bool)
    mask[0] = True
    for i, pt in enumerate(plant_types):
        stats = PLANT_STATS[pt]
        if state.sun >= stats["cost"] and state.plant_cooldowns.get(pt, 0) <= 0:
            for r in range(ROWS):
                for c in range(COLS):
                    if (r, c) not in state.grid:
                        mask[1 + i * (ROWS * COLS) + r * COLS + c] = True
    return mask


def test_env_316_action_space_and_reward_shaping():
    env = PvZSimEnv(difficulty=1)
    assert env.action_space.n == 316
    obs, info = env.reset(seed=42)
    assert "sun" in info
    assert env.get_action_mask().shape == (316,)

    shaped_env = RewardShaperWrapper(env, RewardConfig(scheme=RewardScheme.WAVE_BONUS))
    _, _, terminated, truncated, _ = shaped_env.step(0)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_vectorized_action_mask_matches_legacy_exact():
    engine = PvZEngine(difficulty=1, seed=7)
    engine.state.sun = 250
    for _ in range(15):
        engine.step()
    vec_mask = SimulatorWrapper.get_action_mask(engine.state)
    ref_mask = _legacy_action_mask(engine.state)
    assert np.array_equal(vec_mask, ref_mask)


def test_dualnet_dueling_ddqn_and_parallel_mcts():
    net = PvZDualNet(obs_dim=144, action_dim=316, hidden_dim=64, num_res_blocks=2)
    ddqn = DuelingDDQN(obs_dim=144, action_dim=316, hidden_dim=64)

    obs_b = np.zeros((4, 144), dtype=np.float32)
    mask_b = np.ones((4, 316), dtype=bool)
    probs_b, vals_b = net.predict_batch(obs_b, mask_b)
    assert probs_b.shape == (4, 316)
    assert vals_b.shape == (4,)

    q_vals = ddqn(torch.from_numpy(obs_b))
    assert q_vals.shape == (4, 316)

    engine = PvZEngine(difficulty=1, seed=11)
    mcts = MCTS(net, num_simulations=12, batch_size=4, num_workers=2)
    policy, root_val = mcts.search_parallel(engine)
    assert policy.shape == (316,)
    assert np.isclose(policy.sum(), 1.0, atol=1e-4)
    assert isinstance(root_val, float)

    runner = ParallelMCTSRunner(net, num_simulations=8, num_workers=2)
    batch_res = runner.run_parallel_searches([engine, PvZEngine(difficulty=1, seed=12)])
    assert len(batch_res) == 2
