import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from rl_lab.lunar.agent import load_policy
from rl_lab.lunar.common import PAD_HALF_WIDTH, SUCCESS_THRESHOLD, classify, greedy_episode, make_env, snapshot, terrain
from rl_lab.paths import LUNAR_DIR, LUNAR_RUNS

FINAL_EVAL_SEEDS = list(range(10_000, 10_100))
CHECKPOINT_EVAL_SEEDS = list(range(10_000, 10_020))
REPLAY_SEEDS = [10_000, 10_001, 10_002]
REPLAY_TRAIN_SEED = 0
RESULTS = LUNAR_DIR / "results"
REPLAYS = LUNAR_DIR / "replays"


def eval_run(args):
    run_path, ckpt, seeds = args
    torch.set_num_threads(1)
    net, meta = load_policy(Path(run_path) / "checkpoints" / f"ep{ckpt:03d}.pt")
    env = make_env()
    rows = []
    for s in seeds:
        r = greedy_episode(net, env, s)
        r.update({"algo": meta["algo"], "train_seed": meta["seed"], "checkpoint": ckpt})
        rows.append(r)
    env.close()
    return rows


def random_episode(env, seed, rng, record=False):
    obs, _ = env.reset(seed=int(seed))
    total = 0.0
    n = 0
    frames = [] if record else None
    terminated = truncated = False
    while not (terminated or truncated):
        a = int(rng.integers(4))
        if record:
            frames.append(snapshot(env, obs, a, None))
        obs, r, terminated, truncated, _ = env.step(a)
        total += r
        n += 1
        if record:
            frames[-1]["reward"] = float(r)
            frames[-1]["return"] = float(total)
    out = classify(env, obs, terminated, truncated)
    res = {"seed": int(seed), "return": total, "length": n, "outcome": out, "landed": out == "aterrizaje",
           "success": total >= SUCCESS_THRESHOLD, "on_pad": out == "aterrizaje" and abs(float(obs[0])) <= PAD_HALF_WIDTH}
    if record:
        res["frames"] = frames
        res["final"] = snapshot(env, obs, None, None)
    return res


def compact(o, digits=4):
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        if not math.isfinite(o):
            return None
        return round(o, digits) if digits is not None else o
    if isinstance(o, (list, tuple)):
        return [compact(v, digits) for v in o]
    if isinstance(o, dict):
        return {k: compact(v, digits) for k, v in o.items()}
    return o


def record_replay(net, algo, ckpt, seed, out_dir):
    env = make_env()
    r = greedy_episode(net, env, seed, record=True)
    r["terrain"] = terrain(env)
    r.update({"algo": algo, "checkpoint": ckpt, "train_seed": REPLAY_TRAIN_SEED, "kind": "registrado"})
    env.close()
    (out_dir / f"{algo}_ep{ckpt:03d}_seed{seed}.json").write_text(
        json.dumps(compact(r), allow_nan=False), encoding="utf-8"
    )
    return r


def summarize_group(df):
    return pd.Series(
        {
            "episodes": len(df),
            "mean_return": df["return"].mean(),
            "std_return": df["return"].std(),
            "median_return": df["return"].median(),
            "success_rate": df["success"].mean(),
            "landing_rate": df["landed"].mean(),
            "on_pad_rate": df["on_pad"].mean(),
            "crash_rate": (df["outcome"] == "choque").mean(),
            "timeout_rate": (df["outcome"] == "tiempo_agotado").mean(),
            "out_of_bounds_rate": (df["outcome"] == "fuera_de_limites").mean(),
            "mean_length": df["length"].mean(),
            "mean_q_taken": df["mean_q_taken"].mean() if "mean_q_taken" in df else np.nan,
            "mean_g": df["mean_g"].mean() if "mean_g" in df else np.nan,
            "q_bias": df["q_bias"].mean() if "q_bias" in df else np.nan,
            "q0": df["q0"].mean() if "q0" in df else np.nan,
            "g0": df["g0"].mean() if "g0" in df else np.nan,
        }
    )


def bootstrap_ci(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    return {
        "mean_a": float(a.mean()), "mean_b": float(b.mean()),
        "diff": float(a.mean() - b.mean()),
        "welch_t": float(t.statistic), "welch_p": float(t.pvalue),
        "mannwhitney_u": float(u.statistic), "mannwhitney_p": float(u.pvalue),
        "cohen_d": float((a.mean() - b.mean()) / pooled) if pooled and pooled > 0 else np.nan,
        "n_a": int(len(a)), "n_b": int(len(b)),
    }


def training_summary(runs):
    rows = []
    for run in runs:
        ep = pd.read_csv(run / "episodes.csv")
        meta = json.loads((run / "config.json").read_text(encoding="utf-8"))
        ma = ep["return"].rolling(100).mean()
        reach = ma[ma >= 200]
        rows.append(
            {
                "algo": meta["algo"], "train_seed": meta["seed"], "episodes": len(ep),
                "total_steps": int(ep["total_steps"].iloc[-1]), "updates": int(ep["updates"].iloc[-1]),
                "wall_time_s": float(ep["wall_time"].iloc[-1]),
                "mean_return_last100": float(ep["return"].tail(100).mean()),
                "success_rate_last100": float(ep["success"].tail(100).mean()),
                "landing_rate_last100": float(ep["landed"].tail(100).mean()),
                "best_ma100": float(ma.max()),
                "first_episode_ma100_ge_200": int(reach.index[0] + 1) if len(reach) else None,
                "std_return_last100": float(ep["return"].tail(100).std()),
                "mean_abs_diff_ma100_last200": float(ma.tail(200).diff().abs().mean()),
                "mean_q_last100": float(ep["mean_q_max"].tail(100).mean()),
                "mean_loss_last100": float(ep["loss"].tail(100).mean()),
            }
        )
    return pd.DataFrame(rows)


def merge_checkpoint_rows(current, path, keep_intermediate):
    if not keep_intermediate or not path.is_file():
        return current
    previous = pd.read_csv(path)
    selected_runs = current[["algo", "train_seed"]].drop_duplicates()
    intermediate = previous[previous["checkpoint"] != 600].merge(selected_runs, on=["algo", "train_seed"])
    return pd.concat([current, intermediate], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-checkpoints", action="store_true")
    ap.add_argument("--replays-only", action="store_true")
    a = ap.parse_args()
    if a.replays_only:
        make_replays([0, 50, 100, 200, 300, 400, 500, 600])
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPLAYS.mkdir(parents=True, exist_ok=True)
    runs = sorted(p for p in LUNAR_RUNS.iterdir() if (p / "DONE").exists()
                  and (p / "DONE").read_text(encoding="utf-8").strip() == "600")
    if not runs:
        ap.error("No hay corridas completas de 600 episodios.")
    print("corridas completas:", [r.name for r in runs], flush=True)
    ckpts = json.loads((runs[0] / "config.json").read_text(encoding="utf-8"))["config"]["checkpoints"]
    jobs = [(str(r), 600, FINAL_EVAL_SEEDS) for r in runs]
    if not a.skip_checkpoints:
        jobs += [(str(r), c, CHECKPOINT_EVAL_SEEDS) for r in runs for c in ckpts if c != 600]
    missing = [Path(r) / "checkpoints" / f"ep{c:03d}.pt" for r, c, _ in jobs
               if not (Path(r) / "checkpoints" / f"ep{c:03d}.pt").is_file()]
    if missing:
        ap.error(f"Faltan {len(missing)} checkpoints, por ejemplo {missing[0]}. "
                 "Con --skip-checkpoints se reevalúan los modelos finales y se conservan las evaluaciones intermedias.")
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(eval_run, jobs))
    final_rows = [row for job, res in zip(jobs, results) if job[1] == 600 for row in res]
    final = pd.DataFrame(final_rows)
    final.to_csv(RESULTS / "final_eval_episodes.csv", index=False)
    ck_rows = [row for res in results for row in res if row["seed"] in CHECKPOINT_EVAL_SEEDS]
    ck = merge_checkpoint_rows(pd.DataFrame(ck_rows), RESULTS / "checkpoint_eval_episodes.csv", a.skip_checkpoints)
    ck.to_csv(RESULTS / "checkpoint_eval_episodes.csv", index=False)
    ck.groupby(["algo", "checkpoint"]).apply(summarize_group, include_groups=False).reset_index().to_csv(RESULTS / "checkpoint_summary.csv", index=False)
    ck.groupby(["algo", "train_seed", "checkpoint"]).apply(summarize_group, include_groups=False).reset_index().to_csv(RESULTS / "checkpoint_summary_by_run.csv", index=False)
    env = make_env()
    rng = np.random.default_rng(12345)
    rnd = pd.DataFrame([random_episode(env, s, rng) for s in FINAL_EVAL_SEEDS])
    rnd.to_csv(RESULTS / "random_eval_episodes.csv", index=False)
    by_run = final.groupby(["algo", "train_seed"]).apply(summarize_group, include_groups=False).reset_index()
    by_run.to_csv(RESULTS / "final_summary_by_run.csv", index=False)
    by_algo = final.groupby("algo").apply(summarize_group, include_groups=False).reset_index()
    rnd_s = summarize_group(rnd.assign(mean_q_taken=np.nan, mean_g=np.nan, q_bias=np.nan, q0=np.nan, g0=np.nan))
    rnd_s = rnd_s.astype(object)
    rnd_s["algo"] = "aleatorio"
    by_algo = pd.concat([by_algo, rnd_s.to_frame().T], ignore_index=True)
    by_algo.to_csv(RESULTS / "final_summary_by_algo.csv", index=False)
    train_sum = training_summary(runs)
    train_sum.to_csv(RESULTS / "training_summary.csv", index=False)
    d = by_run[by_run.algo == "dqn"].sort_values("train_seed")
    dd = by_run[by_run.algo == "ddqn"].sort_values("train_seed")
    tests = {
        "unidad_de_analisis": "media por semilla de entrenamiento, evaluación greedy en 100 semillas comunes",
        "return_ddqn_vs_dqn": compare(dd["mean_return"], d["mean_return"]),
        "success_ddqn_vs_dqn": compare(dd["success_rate"], d["success_rate"]),
        "qbias_ddqn_vs_dqn": compare(dd["q_bias"], d["q_bias"]),
        "train_last100_ddqn_vs_dqn": compare(
            train_sum[train_sum.algo == "ddqn"]["mean_return_last100"], train_sum[train_sum.algo == "dqn"]["mean_return_last100"]
        ),
        "paired_same_train_seed": {},
        "bootstrap_ci_mean_return": {
            "dqn": bootstrap_ci(d["mean_return"]), "ddqn": bootstrap_ci(dd["mean_return"]),
        },
        "bootstrap_ci_q_bias": {"dqn": bootstrap_ci(d["q_bias"]), "ddqn": bootstrap_ci(dd["q_bias"])},
    }
    common = sorted(set(d.train_seed) & set(dd.train_seed))
    if len(common) >= 2:
        x = dd.set_index("train_seed").loc[common, "mean_return"].values
        y = d.set_index("train_seed").loc[common, "mean_return"].values
        w = stats.wilcoxon(x, y) if len(common) >= 5 else None
        tests["paired_same_train_seed"] = {
            "n": len(common),
            "mean_diff": float(np.mean(x - y)),
            "paired_t_p": float(stats.ttest_rel(x, y).pvalue),
            "wilcoxon_p": float(w.pvalue) if w is not None else None,
        }
    (RESULTS / "statistical_tests.json").write_text(
        json.dumps(compact(tests, digits=None), indent=2, allow_nan=False), encoding="utf-8"
    )
    env.close()
    make_replays(ckpts)
    print(by_algo.to_string(), flush=True)
    print(json.dumps(tests, indent=2), flush=True)


def make_replays(ckpts):
    REPLAYS.mkdir(parents=True, exist_ok=True)
    env = make_env()
    for algo in ("dqn", "ddqn"):
        run = LUNAR_RUNS / f"{algo}_s{REPLAY_TRAIN_SEED}"
        for c in ckpts:
            net, _ = load_policy(run / "checkpoints" / f"ep{c:03d}.pt")
            for s in REPLAY_SEEDS:
                record_replay(net, algo, c, s, REPLAYS)
    for s in REPLAY_SEEDS:
        r = random_episode(env, s, np.random.default_rng(s), record=True)
        r["terrain"] = terrain(env)
        r.update({"algo": "aleatorio", "checkpoint": None, "kind": "registrado"})
        (REPLAYS / f"aleatorio_seed{s}.json").write_text(json.dumps(compact(r), allow_nan=False), encoding="utf-8")
    env.close()


if __name__ == "__main__":
    main()
