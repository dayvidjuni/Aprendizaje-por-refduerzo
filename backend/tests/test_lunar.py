import numpy as np
import pandas as pd
import pytest
import torch

from rl_lab.lunar.agent import DQNAgent, DQNConfig, QNetwork, ReplayBuffer, td_target
from rl_lab.lunar.common import discounted_returns, greedy_episode, make_env, terrain
from rl_lab.lunar.evaluate import compact, merge_checkpoint_rows
from rl_lab.lunar.train import train


def nets_with(q_policy, q_target):
    policy = QNetwork(2, 3, (4,))
    target = QNetwork(2, 3, (4,))
    policy.forward = lambda x: torch.tensor(q_policy, dtype=torch.float32).repeat(x.shape[0], 1)
    target.forward = lambda x: torch.tensor(q_target, dtype=torch.float32).repeat(x.shape[0], 1)
    return policy, target


def test_dqn_target_uses_max_of_target_network():
    policy, target = nets_with([1.0, 9.0, 2.0], [5.0, 3.0, 7.0])
    y = td_target(policy, target, torch.tensor([1.0]), torch.zeros(1, 2), torch.tensor([0.0]), 0.9, double=False)
    assert torch.isclose(y, torch.tensor([1.0 + 0.9 * 7.0])).all()


def test_double_dqn_selects_with_policy_and_evaluates_with_target():
    policy, target = nets_with([1.0, 9.0, 2.0], [5.0, 3.0, 7.0])
    y = td_target(policy, target, torch.tensor([1.0]), torch.zeros(1, 2), torch.tensor([0.0]), 0.9, double=True)
    assert torch.isclose(y, torch.tensor([1.0 + 0.9 * 3.0])).all()


def test_terminal_transition_has_no_bootstrap():
    policy, target = nets_with([1.0, 9.0, 2.0], [5.0, 3.0, 7.0])
    for double in (False, True):
        y = td_target(policy, target, torch.tensor([-100.0]), torch.zeros(1, 2), torch.tensor([1.0]), 0.99, double)
        assert torch.isclose(y, torch.tensor([-100.0])).all()


def test_double_target_never_exceeds_dqn_target():
    torch.manual_seed(0)
    p, t = QNetwork(8, 4), QNetwork(8, 4)
    s = torch.randn(256, 8)
    r = torch.randn(256)
    d = torch.zeros(256)
    assert (td_target(p, t, r, s, d, 0.99, True) <= td_target(p, t, r, s, d, 0.99, False) + 1e-6).all()


def test_truncation_is_not_stored_as_termination():
    cfg = DQNConfig(warmup_steps=10_000)
    agent = DQNAgent(cfg, seed=0)
    agent.step(np.zeros(8), 0, 1.0, np.ones(8), terminated=False)
    assert agent.buffer.terminated[0] == 0.0


def test_replay_buffer_wraps_and_samples():
    b = ReplayBuffer(5, 8)
    for i in range(7):
        b.add(np.full(8, i), i % 4, float(i), np.full(8, i + 1), i == 6)
    assert b.size == 5 and b.pos == 2
    obs, a, r, nobs, term = b.sample(16, np.random.default_rng(0))
    assert obs.shape == (16, 8) and set(r.numpy().tolist()) <= {2.0, 3.0, 4.0, 5.0, 6.0}


def test_epsilon_schedule():
    agent = DQNAgent(DQNConfig(), seed=0)
    assert agent.epsilon(0) == 1.0
    assert abs(agent.epsilon(100) - 0.99 ** 100) < 1e-12
    assert agent.epsilon(5000) == 0.01


def test_discounted_returns():
    g = discounted_returns([1.0, 1.0, 1.0], 0.5)
    assert np.allclose(g, [1.75, 1.5, 1.0])


def test_missing_diagnostic_is_json_null():
    assert compact({"q_bias": np.float64("nan"), "return": 1.234567}) == {"q_bias": None, "return": 1.2346}


def test_final_reevaluation_preserves_intermediate_checkpoint_rows(tmp_path):
    path = tmp_path / "checkpoint_eval_episodes.csv"
    previous = pd.DataFrame({"algo": ["dqn"] * 3, "train_seed": [0, 0, 1],
                             "checkpoint": [50, 600, 50], "return": [1, 2, 3]})
    previous.to_csv(path, index=False)
    final = pd.DataFrame({"algo": ["dqn"], "train_seed": [0], "checkpoint": [600], "return": [4]})
    merged = merge_checkpoint_rows(final, path, keep_intermediate=True)
    assert list(merged["checkpoint"]) == [600, 50]
    assert list(merged["return"]) == [4, 1]


def test_greedy_episode_is_reproducible_and_recorded():
    torch.manual_seed(0)
    net = QNetwork()
    env = make_env()
    a = greedy_episode(net, env, 123, record=True)
    b = greedy_episode(net, env, 123, record=True)
    assert a["return"] == b["return"] and len(a["frames"]) == a["length"]
    assert {"x", "y", "angle", "legs", "contact", "action", "q"} <= set(a["frames"][0])
    t = terrain(env)
    assert t["helipad_x1"] < t["helipad_x2"] and len(t["surface"]) > 5


def test_training_resume_matches_uninterrupted(tmp_path):
    over = {"checkpoints": (0, 4), "probe_episodes": 1, "warmup_steps": 50}
    import rl_lab.lunar.train as tr
    old = tr.RESUME_EVERY
    tr.RESUME_EVERY = 2
    try:
        full = train("ddqn", 3, episodes=4, root=tmp_path / "a", overrides=over, log_every=100)
        part = train("ddqn", 3, episodes=2, root=tmp_path / "b", overrides=over, log_every=100)
        (part / "DONE").unlink()
        resumed = train("ddqn", 3, episodes=4, root=tmp_path / "b", overrides=over, log_every=100)
    finally:
        tr.RESUME_EVERY = old
    a = pd.read_csv(full / "episodes.csv")
    b = pd.read_csv(resumed / "episodes.csv")
    assert len(a) == len(b) == 4
    assert np.allclose(a["return"], b["return"])
    assert (resumed / "checkpoints" / "ep004.pt").exists()
    with pytest.raises(ValueError, match="ya contiene"):
        train("ddqn", 3, episodes=3, root=tmp_path / "b", overrides=over)
    (resumed / "resume_state.pt").unlink()
    assert train("ddqn", 3, episodes=4, root=tmp_path / "b", overrides=over) == resumed
    with pytest.raises(ValueError, match="resume_state.pt"):
        train("ddqn", 3, episodes=5, root=tmp_path / "b", overrides=over)
