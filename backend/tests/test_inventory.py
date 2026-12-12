import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env as gym_check_env
from stable_baselines3.common.env_checker import check_env

from rl_lab.inventory.env import InventoryEnv, InventoryParams, day_economics
from rl_lab.inventory.policies import RandomPolicy, SSPolicy, run_episode, tune_ss


def test_env_passes_checkers():
    check_env(InventoryEnv(), warn=True)
    gym_check_env(InventoryEnv(), skip_render_check=True)


def test_day_economics_components():
    p = InventoryParams()
    d = day_economics(10, 30, 25, p)
    assert d["received"] == 30 and d["available"] == 40 and d["sold"] == 25 and d["unmet"] == 0
    assert d["inventory_end"] == 15
    expected = 12 * 25 - 6 * 30 - 40 - 0.2 * 15
    assert d["profit"] == pytest.approx(expected)


def test_stockout_is_lost_and_penalized():
    p = InventoryParams()
    d = day_economics(5, 0, 12, p)
    assert d["sold"] == 5 and d["unmet"] == 7 and d["inventory_end"] == 0
    assert d["order_cost"] == 0 and d["penalty"] == pytest.approx(28)


def test_capacity_limits_received_and_cost():
    p = InventoryParams()
    d = day_economics(140, 100, 0, p)
    assert d["received"] == 10 and d["purchase_cost"] == pytest.approx(60)


def test_salvage_only_last_day():
    p = InventoryParams()
    assert day_economics(50, 0, 10, p)["salvage"] == 0
    assert day_economics(50, 0, 10, p, last_day=True)["salvage"] == pytest.approx(6 * 40)


def test_demand_independent_of_policy():
    env = InventoryEnv()
    a = run_episode(SSPolicy(20, 95), env, 77, record=True)
    b = run_episode(RandomPolicy(1), env, 77, record=True)
    assert [d["demand"] for d in a["days"]] == [d["demand"] for d in b["days"]]
    assert a["days"][0]["inventory_start"] == b["days"][0]["inventory_start"]


def test_episode_length_and_truncation():
    env = InventoryEnv()
    env.reset(seed=0)
    n = 0
    while True:
        _, _, term, trunc, _ = env.step(0)
        n += 1
        assert not term
        if trunc:
            break
    assert n == env.p.horizon


def test_reward_equals_sum_of_profit_components():
    env = InventoryEnv()
    r = run_episode(SSPolicy(20, 95), env, 5)
    parts = r["revenue"] + r["salvage"] - r["purchase_cost"] - r["order_cost"] - r["holding_cost"] - r["penalty"]
    assert r["profit"] == pytest.approx(parts)


def test_ss_policy_rule():
    env = InventoryEnv()
    env.reset(seed=0)
    pol = SSPolicy(20, 95)
    env.inventory = 20
    assert env.action_to_qty(pol(env, None)) == 75
    env.inventory = 21
    assert pol(env, None) == 0


def test_poisson_mean_matches_scenario():
    env = InventoryEnv(InventoryParams(scenario="estacional"))
    ds = []
    for s in range(300):
        env.reset(seed=s)
        ds.append(env.demand[:7])
    means = np.mean(ds, axis=0)
    assert np.allclose(means, env.p.lambdas, atol=1.0)


def test_tuning_returns_best_of_grid():
    best, grid = tune_ss(InventoryParams(), seeds=[1, 2, 3], s_grid=[10, 20], S_grid=[60, 95])
    assert best["mean_profit"] == max(g["mean_profit"] for g in grid)
