import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from rl_lab.exp2.common import LUNAR2
from rl_lab.lunar.agent import load_policy
from rl_lab.lunar.common import discounted_returns
from rl_lab.paths import LUNAR_RUNS

GAMMA = 0.99
DIAG_SEEDS = list(range(4_500_000, 4_500_020))
STATE_SEEDS = DIAG_SEEDS[:10]
PREFIXES = (0, 30, 60)
CAP = 3000
MARGIN = 700
CONT_HORIZON = 1500
K_CONT = 3
CKPTS = [0, 50, 100, 200, 300, 400, 500, 600]
OUT = LUNAR2 / "diagnostico_q"


def greedy(net, obs):
    with torch.no_grad():
        q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
    return int(q.argmax()), q


def onpolicy_job(args):
    path, tags = args
    torch.set_num_threads(1)
    net, _ = load_policy(path)
    env = gym.make("LunarLander-v3", max_episode_steps=CAP)
    rows = []
    for s in DIAG_SEEDS:
        obs, _ = env.reset(seed=s)
        qs, rs = [], []
        term = trunc = False
        while not (term or trunc):
            a, q = greedy(net, obs)
            qs.append(q[a])
            obs, r, term, trunc, _ = env.step(a)
            rs.append(r)
        g = discounted_returns(rs, GAMMA)
        n = len(rs) if term else max(0, len(rs) - MARGIN)
        e = np.array(qs[:n]) - g[:n]
        rows.append({**tags, "seed": s, "length": len(rs), "terminated": bool(term), "n_valid": int(n),
                     "sum_err": float(e.sum()), "sum_abs": float(np.abs(e).sum()), "sum_sq": float((e ** 2).sum()),
                     "n_over": int((e > 0).sum()), "n_under": int((e < 0).sum()), "q0": float(qs[0]), "g0": float(g[0]),
                     "undiscounted_return": float(sum(rs))})
    env.close()
    return rows


def state_specs():
    specs = []
    env = gym.make("LunarLander-v3")
    for s in STATE_SEEDS:
        rng = np.random.default_rng(s)
        acts = rng.integers(4, size=max(PREFIXES)).tolist()
        for L in PREFIXES:
            env.reset(seed=s)
            ok = True
            for a in acts[:L]:
                _, _, term, trunc, _ = env.step(a)
                if term or trunc:
                    ok = False
                    break
            if ok:
                specs.append({"state_id": f"{s}_{L}", "seed": s, "prefix": acts[:L]})
    env.close()
    return specs


def replay(env, spec):
    obs, _ = env.reset(seed=spec["seed"])
    for a in spec["prefix"]:
        obs, *_ = env.step(a)
    return obs


def common_job(args):
    path, tags, specs = args
    torch.set_num_threads(1)
    net, _ = load_policy(path)
    env = gym.make("LunarLander-v3", max_episode_steps=max(PREFIXES) + CONT_HORIZON + 5)
    rows = []
    for si, spec in enumerate(specs):
        obs0 = replay(env, spec)
        _, q_est = greedy(net, obs0)
        for a0 in range(4):
            gs, cut = [], 0
            for k in range(K_CONT):
                obs = replay(env, spec)
                env.unwrapped.np_random = np.random.default_rng(7_000_000 + si * 100 + a0 * 10 + k)
                obs, r, term, trunc, _ = env.step(a0)
                rs = [r]
                steps = 1
                while not (term or trunc) and steps < CONT_HORIZON:
                    a, _ = greedy(net, obs)
                    obs, r, term, trunc, _ = env.step(a)
                    rs.append(r)
                    steps += 1
                cut += int(not term)
                gs.append(discounted_returns(rs, GAMMA)[0])
            rows.append({**tags, "state_id": spec["state_id"], "action": a0, "q_est": float(q_est[a0]),
                         "greedy_action": int(q_est.argmax()), "mc_mean": float(np.mean(gs)),
                         "mc_se": float(np.std(gs, ddof=1) / np.sqrt(len(gs))), "n_cut": cut})
    env.close()
    return rows


def run_list(groups):
    out = []
    for name, root in groups:
        for d in sorted(Path(root).glob("*_s*")):
            if (d / "DONE").exists() and (d / "DONE").read_text(encoding="utf-8").strip() == "600":
                meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
                for c in CKPTS:
                    out.append((str(d / "checkpoints" / f"ep{c:03d}.pt"),
                                {"grupo": name, "algo": meta["algo"], "train_seed": meta["seed"], "checkpoint": c}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["onpolicy", "comunes"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--grupos", nargs="*", default=["v2", "historico"])
    a = ap.parse_args()
    roots = {"v2": LUNAR2 / "runs", "historico": LUNAR_RUNS}
    jobs = run_list([(g, roots[g]) for g in a.grupos])
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        if a.etapa == "onpolicy":
            rows = [r for rr in ex.map(onpolicy_job, jobs, chunksize=1) for r in rr]
            df = pd.DataFrame(rows)
            df.to_csv(OUT / f"onpolicy_{'_'.join(a.grupos)}.csv", index=False)
            g = df.groupby(["grupo", "algo", "checkpoint"])[["sum_err", "n_valid"]].sum()
            print((g["sum_err"] / g["n_valid"]).round(2).unstack(-1))
        else:
            specs = state_specs()
            (OUT / "estados_comunes.json").write_text(json.dumps(specs), encoding="utf-8")
            rows = [r for rr in ex.map(common_job, [(p, t, specs) for p, t in jobs], chunksize=1) for r in rr]
            df = pd.DataFrame(rows)
            df.to_csv(OUT / f"comunes_{'_'.join(a.grupos)}.csv", index=False)
            print(len(df), "filas")


if __name__ == "__main__":
    main()
