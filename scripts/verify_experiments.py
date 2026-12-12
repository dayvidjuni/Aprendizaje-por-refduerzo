"""Reevalúa los modelos guardados y contrasta los CSV sin escribir en experiments/."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from rl_lab.inventory.evaluate import METRICS, eval_policies, paired, traces
from rl_lab.inventory.policies import EVAL_SEEDS
from rl_lab.lunar.agent import DQNConfig, load_policy
from rl_lab.lunar.common import make_env
from rl_lab.lunar.evaluate import FINAL_EVAL_SEEDS, compare, eval_run, random_episode, summarize_group
from rl_lab.paths import INVENTORY_DIR, LUNAR_DIR, LUNAR_RUNS


def same_rows(actual, expected, keys):
    order = lambda frame: frame.sort_values(keys).reset_index(drop=True)
    assert_frame_equal(order(actual[expected.columns]), order(expected),
                       check_dtype=False, rtol=1e-8, atol=1e-8)


def verify_lunar(pool):
    results = LUNAR_DIR / "results"
    keys = ["algo", "train_seed", "checkpoint", "seed"]
    cfg = DQNConfig()
    final = pd.read_csv(results / "final_eval_episodes.csv")
    recorded = pd.read_csv(results / "checkpoint_eval_episodes.csv")
    jobs = []
    selected = []
    initial_weights = {}
    for algo in ("dqn", "ddqn"):
        for seed in range(5):
            run = LUNAR_RUNS / f"{algo}_s{seed}"
            episodes = pd.read_csv(run / "episodes.csv")
            probes = pd.read_csv(run / "probes.csv")
            meta = json.loads((run / "config.json").read_text(encoding="utf-8"))
            assert meta["config"] == DQNConfig(algo=algo).to_dict()
            assert (run / "DONE").read_text(encoding="utf-8").strip() == "600"
            assert episodes["episode"].tolist() == list(range(1, 601))
            for episode in cfg.checkpoints:
                probe_seeds = probes.loc[probes.episode == episode, "seed"].tolist()
                assert probe_seeds == list(range(50000, 50010))
                path = run / "checkpoints" / f"ep{episode:03d}.pt"
                if not path.is_file() and seed != 0 and episode != 600:
                    continue
                _, checkpoint = load_policy(path)
                assert (checkpoint["algo"], checkpoint["seed"], checkpoint["episode"]) == (algo, seed, episode)
                assert checkpoint["total_steps"] == (int(episodes.iloc[episode - 1].total_steps) if episode else 0)
                if episode == 0:
                    weights = checkpoint["policy"]
                    paired_weights = initial_weights.setdefault(seed, weights)
                    assert all(torch.equal(weights[key], paired_weights[key]) for key in weights)
                sample = recorded.query("algo == @algo and train_seed == @seed and checkpoint == @episode")
                seeds = FINAL_EVAL_SEEDS if episode == 600 else list(range(10000, 10020))
                if episode != 600:
                    assert sorted(sample.seed.tolist()) == seeds
                    selected.append(sample)
                jobs.append((str(run), episode, seeds))
    rerun = pd.DataFrame([row for job in pool.map(eval_run, jobs) for row in job])
    same_rows(rerun, pd.concat([final, *selected], ignore_index=True), keys)
    env = make_env()
    try:
        rng = np.random.default_rng(12345)
        random = pd.DataFrame([random_episode(env, seed, rng) for seed in FINAL_EVAL_SEEDS])
    finally:
        env.close()
    same_rows(random, pd.read_csv(results / "random_eval_episodes.csv"), ["seed"])
    for name, sample, group in (
        ("final_summary_by_run", final, ["algo", "train_seed"]),
        ("checkpoint_summary", recorded, ["algo", "checkpoint"]),
        ("checkpoint_summary_by_run", recorded, ["algo", "train_seed", "checkpoint"]),
    ):
        summary = sample.groupby(group).apply(summarize_group, include_groups=False).reset_index()
        same_rows(summary, pd.read_csv(results / f"{name}.csv"), group)
    by_algo = final.groupby("algo").apply(summarize_group, include_groups=False).reset_index()
    by_algo = pd.concat([by_algo, summarize_group(random).to_frame().T.assign(algo="aleatorio")], ignore_index=True)
    same_rows(by_algo, pd.read_csv(results / "final_summary_by_algo.csv"), ["algo"])
    means = final.groupby(["algo", "train_seed"])["return"].mean()
    stats = json.loads((results / "statistical_tests.json").read_text(encoding="utf-8"))
    test = compare(means.loc["ddqn"], means.loc["dqn"])
    assert np.isclose(test["welch_p"], stats["return_ddqn_vs_dqn"]["welch_p"])
    print(f"Lunar: {len(jobs)} checkpoints cargados, {len(rerun)} episodios greedy y {len(random)} aleatorios verificados.",
          flush=True)


def verify_inventory(pool):
    results = INVENTORY_DIR / "results"
    tuned = json.loads((results / "ss_tuned.json").read_text(encoding="utf-8"))["best"]
    for scenario, spec in tuned.items():
        grid = pd.read_csv(results / f"ss_grid_{scenario}.csv")
        best = grid.loc[grid.mean_profit.idxmax()]
        assert (best.s, best.S) == (spec["s"], spec["S"])
        assert np.isclose(best.mean_profit, spec["mean_profit"])
        saved = json.loads((INVENTORY_DIR / "traces" / f"{scenario}.json").read_text(encoding="utf-8"))
        assert traces(scenario, spec) == saved
        for seed in range(3):
            folder = INVENTORY_DIR / "ppo" / f"{scenario}_s{seed}"
            training = pd.read_csv(folder / "training.csv")
            assert len(training) == 10_032 and training.length.eq(60).all()
            with ZipFile(folder / "model.zip") as model:
                assert json.loads(model.read("data"))["num_timesteps"] == 602_112
    expected = pd.read_csv(results / "eval_episodes.csv")
    conditions = expected[["train_scenario", "eval_scenario"]].drop_duplicates().itertuples(index=False, name=None)
    jobs = [(train, evaluate, tuned[train], EVAL_SEEDS) for train, evaluate in conditions]
    rerun = pd.DataFrame([row for job in pool.map(eval_policies, *zip(*jobs)) for row in job])
    keys = ["train_scenario", "eval_scenario", "policy", "ppo_seed", "seed"]
    same_rows(rerun, expected, keys)
    formula = rerun.revenue + rerun.salvage - rerun.purchase_cost - rerun.order_cost - rerun.holding_cost - rerun.penalty
    np.testing.assert_allclose(rerun.profit, formula)
    groups = ["train_scenario", "eval_scenario", "policy"]
    same_rows(rerun.groupby(groups)[METRICS].mean().reset_index(),
              pd.read_csv(results / "summary_pooled.csv"), groups)
    saved_tests = json.loads((results / "statistical_tests.json").read_text(encoding="utf-8"))
    for (train, evaluate), group in rerun.groupby(groups[:2]):
        values = group.pivot(index="seed", columns=["policy", "ppo_seed"], values="profit")
        assert len(values) == 200 and not values.isna().any().any()
        comparison = paired(values["PPO"].mean(axis=1), values["sS"].iloc[:, 0])
        saved = saved_tests[f"{train}->{evaluate}"]["PPO_media_semillas_vs_sS"]
        for key, value in comparison.items():
            assert np.isclose(value, saved[key]) if value is not None else saved[key] is None
    print(f"Inventarios: {len(rerun)} episodios, 18 trazas, máximos de rejilla y comparaciones pareadas verificados.",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", choices=["lunar", "inventory"])
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.only != "inventory":
            verify_lunar(pool)
        if args.only != "lunar":
            verify_inventory(pool)
