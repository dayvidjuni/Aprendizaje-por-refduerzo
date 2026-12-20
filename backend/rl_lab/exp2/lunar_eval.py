import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from rl_lab.exp2 import hpo
from rl_lab.exp2.common import EXP2, LUNAR2, atomic_write_json
from rl_lab.lunar.agent import load_policy
from rl_lab.lunar.common import PAD_HALF_WIDTH, SUCCESS_THRESHOLD, classify
from rl_lab.paths import LUNAR_RUNS

VAL_SEEDS = list(range(2_000_000, 2_000_100))
TEST_SEEDS = list(range(3_000_000, 3_000_200))
ROBUST_SEEDS = list(range(4_000_000, 4_000_100))
SELECTABLE = [50, 100, 200, 300, 400, 500, 600]
CONDITIONS = {
    "estandar": {"env": {}, "mass": 1.0},
    "viento_moderado": {"env": {"enable_wind": True, "wind_power": 5.0, "turbulence_power": 0.0}, "mass": 1.0},
    "viento_intenso": {"env": {"enable_wind": True, "wind_power": 15.0, "turbulence_power": 0.0}, "mass": 1.0},
    "turbulencia": {"env": {"enable_wind": True, "wind_power": 0.0, "turbulence_power": 1.5}, "mass": 1.0},
    "masa_menos20": {"env": {}, "mass": 0.8},
    "masa_mas20": {"env": {}, "mass": 1.2},
}
OUT = LUNAR2 / "evaluacion"


class MassScale(gym.Wrapper):
    def __init__(self, env, factor):
        super().__init__(env)
        self.factor = factor
        self.effective = {}

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        u = self.env.unwrapped
        nominal = u.lander.mass + sum(l.mass for l in u.legs)
        if self.factor != 1.0:
            for body in [u.lander] + list(u.legs):
                for f in body.fixtures:
                    f.density = f.density * self.factor
                body.ResetMassData()
        eff = u.lander.mass + sum(l.mass for l in u.legs)
        self.effective = {"masa_nominal": nominal, "masa_efectiva": eff, "factor_efectivo": eff / nominal}
        info = dict(info)
        info.update(self.effective)
        return obs, info


def make_env(condition="estandar", max_steps=None):
    c = CONDITIONS[condition]
    kw = dict(c["env"])
    if max_steps:
        kw["max_episode_steps"] = max_steps
    env = gym.make("LunarLander-v3", **kw)
    return MassScale(env, c["mass"]) if c["mass"] != 1.0 else env


def run_episode(net, env, seed, rng=None):
    obs, info = env.reset(seed=int(seed))
    total, n, main, side = 0.0, 0, 0, 0
    term = trunc = False
    while not (term or trunc):
        if net is None:
            a = int(rng.integers(4))
        else:
            with torch.no_grad():
                a = int(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax())
        main += a == 2
        side += a in (1, 3)
        obs, r, term, trunc, _ = env.step(a)
        total += r
        n += 1
    out = classify(env, obs, term, trunc)
    u = env.unwrapped
    res = {"seed": int(seed), "return": total, "length": n, "outcome": out, "landed": out == "aterrizaje",
           "on_pad": out == "aterrizaje" and abs(float(obs[0])) <= PAD_HALF_WIDTH, "success": total >= SUCCESS_THRESHOLD,
           "crash": out == "choque", "timeout": out == "tiempo_agotado", "out_of_bounds": out == "fuera_de_limites",
           "terminated": bool(term), "truncated": bool(trunc and not term), "main_engine_steps": int(main),
           "side_engine_steps": int(side), "fuel_proxy": 0.3 * main + 0.03 * side}
    res.update({k: v for k, v in info.items() if k.startswith("masa") or k.startswith("factor")})
    res["wind_enabled"] = bool(getattr(u, "enable_wind", False))
    res["wind_power"] = float(getattr(u, "wind_power", 0.0))
    res["turbulence_power"] = float(getattr(u, "turbulence_power", 0.0))
    return res


def eval_job(args):
    ckpt_path, seeds, condition, tags = args
    torch.set_num_threads(1)
    env = make_env(condition)
    if ckpt_path is None:
        net, rng = None, np.random.default_rng(12345)
    else:
        net, _ = load_policy(ckpt_path)
        rng = None
    rows = []
    for s in seeds:
        r = run_episode(net, env, s, rng)
        r.update(tags)
        r["condition"] = condition
        rows.append(r)
    env.close()
    return rows


def runs(root):
    out = []
    for d in sorted(Path(root).glob("*_s*")):
        done = d / "DONE"
        if done.exists():
            meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
            out.append((d, meta, int(done.read_text(encoding="utf-8").strip())))
    return out


def pmap(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return [r for rows in ex.map(eval_job, jobs, chunksize=1) for r in rows]


def validate(root, name, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    sel_path = OUT / f"seleccion_{name}.json"
    selection = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
    todo = [(d, m) for d, m, n in runs(root) if n == 600 and d.name not in selection]
    if not todo:
        return selection
    jobs = [(str(d / "checkpoints" / f"ep{c:03d}.pt"), VAL_SEEDS, "estandar",
             {"run": d.name, "algo": m["algo"], "train_seed": m["seed"], "checkpoint": c}) for d, m in todo for c in SELECTABLE]
    df = pd.DataFrame(pmap(jobs, workers))
    prev = OUT / f"validacion_{name}.csv"
    if prev.exists():
        df = pd.concat([pd.read_csv(prev), df], ignore_index=True)
    df.to_csv(prev, index=False)
    for d, m in todo:
        g = df[df.run == d.name].groupby("checkpoint")["return"].mean()
        best = int(max(g.index[g == g.max()]))
        selection[d.name] = {"algo": m["algo"], "train_seed": m["seed"], "checkpoint": best, "val_mean_return": float(g.max()),
                             "val_por_checkpoint": {int(k): float(v) for k, v in g.items()},
                             "seleccionado_en": datetime.now().isoformat(timespec="seconds"),
                             "semillas_validacion": [VAL_SEEDS[0], VAL_SEEDS[-1]], "n_validacion": len(VAL_SEEDS)}
    atomic_write_json(sel_path, selection)
    return selection


def test(root, name, workers, with_hist=False):
    sel = json.loads((OUT / f"seleccion_{name}.json").read_text(encoding="utf-8"))
    jobs = []
    for d, m, n in runs(root):
        if d.name not in sel:
            continue
        for kind, c in (("seleccionado", sel[d.name]["checkpoint"]), ("ep400", 400), ("ep600", 600)):
            jobs.append((str(d / "checkpoints" / f"ep{c:03d}.pt"), TEST_SEEDS, "estandar",
                         {"run": d.name, "algo": m["algo"], "train_seed": m["seed"], "checkpoint": c, "modelo": kind, "origen": name}))
    if with_hist:
        for d, m, n in runs(LUNAR_RUNS):
            for c in (400, 600):
                jobs.append((str(d / "checkpoints" / f"ep{c:03d}.pt"), TEST_SEEDS, "estandar",
                             {"run": d.name, "algo": m["algo"], "train_seed": m["seed"], "checkpoint": c, "modelo": f"ep{c}", "origen": "historico"}))
        jobs.append((None, TEST_SEEDS, "estandar", {"run": "aleatorio", "algo": "aleatorio", "modelo": "aleatorio", "origen": "referencia"}))
    df = pd.DataFrame(pmap(jobs, workers))
    df.to_csv(OUT / f"prueba_{name}.csv", index=False)
    return df


def robustness(root, name, workers):
    sel = json.loads((OUT / f"seleccion_{name}.json").read_text(encoding="utf-8"))
    jobs = []
    for d, m, n in runs(root):
        if d.name in sel:
            c = sel[d.name]["checkpoint"]
            for cond in CONDITIONS:
                jobs.append((str(d / "checkpoints" / f"ep{c:03d}.pt"), ROBUST_SEEDS, cond,
                             {"run": d.name, "algo": m["algo"], "train_seed": m["seed"], "checkpoint": c}))
    for cond in CONDITIONS:
        jobs.append((None, ROBUST_SEEDS, cond, {"run": "aleatorio", "algo": "aleatorio"}))
    df = pd.DataFrame(pmap(jobs, workers))
    df.to_csv(OUT / f"robustez_{name}.csv", index=False)
    return df


def hpo_search_eval(workers):
    cfgs = hpo.configs()
    out = EXP2 / "hpo" / "lunar_busqueda.csv"
    jobs = []
    for c in cfgs["lunar"]:
        for d, m, n in runs(LUNAR2 / "hpo" / c["id"]):
            if n == hpo.LUNAR_SEARCH_EPISODES:
                jobs.append((str(d / "checkpoints" / f"ep{hpo.LUNAR_SEARCH_EPISODES:03d}.pt"), hpo.LUNAR_HPO_VAL_SEEDS, "estandar",
                             {"config": c["id"], "algo": m["algo"], "train_seed": m["seed"]}))
    df = pd.DataFrame(pmap(jobs, workers))
    df.to_csv(out, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["validar", "probar", "robustez", "hpo"])
    ap.add_argument("--grupo", default="principal")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    root = LUNAR2 / "runs" if a.grupo == "principal" else LUNAR2 / "reval" / a.grupo
    if a.etapa == "validar":
        s = validate(root, a.grupo, a.workers)
        print({k: v["checkpoint"] for k, v in s.items()})
    elif a.etapa == "probar":
        df = test(root, a.grupo, a.workers, with_hist=a.grupo == "principal")
        print(df.groupby(["origen", "algo", "modelo"])["return"].agg(["mean", "count"]).round(2))
    elif a.etapa == "robustez":
        df = robustness(root, a.grupo, a.workers)
        print(df.groupby(["condition", "algo"])["return"].mean().round(1).unstack())
    else:
        df = hpo_search_eval(a.workers)
        print(df.groupby(["algo", "config"])["return"].mean().round(1).unstack(0))


if __name__ == "__main__":
    main()
