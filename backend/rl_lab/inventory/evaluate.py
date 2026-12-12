import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from stable_baselines3 import PPO

from rl_lab.inventory.env import InventoryEnv, InventoryParams, SCENARIOS
from rl_lab.inventory.policies import (
    EVAL_SEEDS, PPO_TRAIN_SEEDS, TUNING_SEEDS, PPOPolicy, RandomPolicy, SSPolicy, run_episode, tune_ss,
)
from rl_lab.paths import INVENTORY_DIR

RESULTS = INVENTORY_DIR / "results"
TRACES = INVENTORY_DIR / "traces"
TRACE_SEEDS = EVAL_SEEDS[:3]
METRICS = ["profit", "revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage",
           "service_level", "avg_inventory", "unmet", "sold", "demand", "orders"]


def tune_job(scenario):
    best, grid = tune_ss(InventoryParams(scenario=scenario))
    return scenario, best, grid


def eval_policies(scenario, eval_scenario, ss, seeds):
    torch.set_num_threads(1)
    env = InventoryEnv(InventoryParams(scenario=eval_scenario))
    rows = []
    pols = [("sS", None, SSPolicy(ss["s"], ss["S"]))]
    for sd in PPO_TRAIN_SEEDS:
        path = INVENTORY_DIR / "ppo" / f"{scenario}_s{sd}" / "model.zip"
        if path.exists():
            pols.append(("PPO", sd, PPOPolicy(PPO.load(path, device="cpu"))))
    pols.append(("aleatoria", None, RandomPolicy(7)))
    for name, sd, pol in pols:
        for s in seeds:
            r = run_episode(pol, env, s)
            r.update({"policy": name, "ppo_seed": sd, "train_scenario": scenario, "eval_scenario": eval_scenario})
            rows.append(r)
    return rows


def traces(scenario, ss):
    env = InventoryEnv(InventoryParams(scenario=scenario))
    out = {}
    pols = {"sS": SSPolicy(ss["s"], ss["S"])}
    path = INVENTORY_DIR / "ppo" / f"{scenario}_s0" / "model.zip"
    if path.exists():
        pols["PPO"] = PPOPolicy(PPO.load(path, device="cpu"))
    for name, pol in pols.items():
        for s in TRACE_SEEDS:
            r = run_episode(pol, env, s, record=True)
            out[f"{name}_{s}"] = r
    return out


def paired(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    diff = a - b
    t = stats.ttest_rel(a, b)
    w = stats.wilcoxon(a, b) if np.any(diff != 0) else None
    rng = np.random.default_rng(0)
    boots = rng.choice(diff, size=(10_000, len(diff))).mean(axis=1)
    return {
        "mean_diff": float(diff.mean()), "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)), "paired_t_p": float(t.pvalue),
        "wilcoxon_p": float(w.pvalue) if w is not None else None, "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()), "n": int(len(diff)),
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    TRACES.mkdir(parents=True, exist_ok=True)
    scenarios = list(SCENARIOS)
    with ProcessPoolExecutor(3) as ex:
        tuned = list(ex.map(tune_job, scenarios))
    ss_params = {}
    for sc, best, grid in tuned:
        ss_params[sc] = best
        pd.DataFrame(grid).to_csv(RESULTS / f"ss_grid_{sc}.csv", index=False)
    (RESULTS / "ss_tuned.json").write_text(json.dumps({"tuning_seeds": [TUNING_SEEDS[0], TUNING_SEEDS[-1]], "best": ss_params}, indent=2), encoding="utf-8")
    jobs = [(sc, sc, ss_params[sc], EVAL_SEEDS) for sc in scenarios]
    jobs += [("estable", "alta", ss_params["estable"], EVAL_SEEDS), ("estable", "estacional", ss_params["estable"], EVAL_SEEDS)]
    with ProcessPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(eval_policies, *zip(*jobs)))
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(RESULTS / "eval_episodes.csv", index=False)
    df["policy_id"] = df.apply(lambda r: r["policy"] if pd.isna(r["ppo_seed"]) else f"PPO_s{int(r['ppo_seed'])}", axis=1)
    summ = df.groupby(["train_scenario", "eval_scenario", "policy_id"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(RESULTS / "summary_by_policy.csv", index=False)
    pooled = df.groupby(["train_scenario", "eval_scenario", "policy"])[METRICS].mean().reset_index()
    pooled.to_csv(RESULTS / "summary_pooled.csv", index=False)
    tests = {}
    for (tr, ev), g in df.groupby(["train_scenario", "eval_scenario"]):
        ss = g[g.policy == "sS"].sort_values("seed")["profit"].values
        key = f"{tr}->{ev}"
        tests[key] = {}
        for sd in PPO_TRAIN_SEEDS:
            pp = g[(g.policy == "PPO") & (g.ppo_seed == sd)].sort_values("seed")["profit"].values
            if len(pp):
                tests[key][f"PPO_s{sd}_vs_sS"] = paired(pp, ss)
        ppo_mean = g[g.policy == "PPO"].groupby("seed")["profit"].mean().sort_index().values
        if len(ppo_mean):
            tests[key]["PPO_media_semillas_vs_sS"] = paired(ppo_mean, ss)
    (RESULTS / "statistical_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    for sc in scenarios:
        tr = traces(sc, ss_params[sc])
        (TRACES / f"{sc}.json").write_text(json.dumps(tr), encoding="utf-8")
    train_rows = []
    for sc in scenarios:
        for sd in PPO_TRAIN_SEEDS:
            p = INVENTORY_DIR / "ppo" / f"{sc}_s{sd}" / "config.json"
            if p.exists():
                meta = json.loads(p.read_text(encoding="utf-8"))
                t = pd.read_csv(p.parent / "training.csv")
                train_rows.append({"scenario": sc, "seed": sd, "train_seconds": meta["train_seconds"],
                                   "episodes": len(t), "profit_last200": t["profit"].tail(200).mean()})
    pd.DataFrame(train_rows).to_csv(RESULTS / "ppo_training_summary.csv", index=False)
    print(json.dumps(ss_params, indent=2))
    print(pooled[["train_scenario", "eval_scenario", "policy", "profit", "service_level", "avg_inventory"]].to_string())
    print(json.dumps(tests, indent=2))


if __name__ == "__main__":
    main()
