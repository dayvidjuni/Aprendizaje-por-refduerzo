import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rl_lab.inventory.env import DAY_NAMES, SCENARIO_LABELS, SCENARIOS, InventoryEnv, InventoryParams
from rl_lab.inventory.policies import PPOPolicy, SSPolicy, run_episode
from rl_lab.lunar.agent import DQNConfig, load_policy
from rl_lab.lunar.common import greedy_episode, make_env, terrain
from rl_lab.lunar.evaluate import compact, random_episode
from rl_lab.paths import INVENTORY_DIR, LUNAR_DIR, LUNAR_RUNS, ROOT

torch.set_num_threads(2)

app = FastAPI(title="Reinforcement Lab API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
from rl_lab.api.v2 import router as v2_router

app.include_router(v2_router)

LUNAR_RESULTS = LUNAR_DIR / "results"
LUNAR_REPLAYS = LUNAR_DIR / "replays"
INV_RESULTS = INVENTORY_DIR / "results"
INV_TRACES = INVENTORY_DIR / "traces"

EXPORTS = {
    "lunar_resumen_final": LUNAR_RESULTS / "final_summary_by_algo.csv",
    "lunar_resumen_por_semilla": LUNAR_RESULTS / "final_summary_by_run.csv",
    "lunar_episodios_evaluacion": LUNAR_RESULTS / "final_eval_episodes.csv",
    "lunar_checkpoints": LUNAR_RESULTS / "checkpoint_summary.csv",
    "lunar_entrenamiento": LUNAR_RESULTS / "training_summary.csv",
    "lunar_curvas": LUNAR_RESULTS / "training_curves.csv",
    "inventario_resumen": INV_RESULTS / "summary_by_policy.csv",
    "inventario_episodios": INV_RESULTS / "eval_episodes.csv",
    "inventario_resumen_agregado": INV_RESULTS / "summary_pooled.csv",
    "hiperparametros": ROOT / "experiments" / "HIPERPARAMETROS.csv",
}


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def records(p: Path):
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return json.loads(df.to_json(orient="records"))


def lunar_runs():
    out = []
    if not LUNAR_RUNS.exists():
        return out
    for run in sorted(LUNAR_RUNS.iterdir()):
        if not run.is_dir():
            continue
        cks = sorted(int(p.stem[2:]) for p in (run / "checkpoints").glob("ep*.pt")) if (run / "checkpoints").exists() else []
        algo, seed = run.name.rsplit("_s", 1)
        n = 0
        if (run / "episodes.csv").exists():
            n = sum(1 for _ in open(run / "episodes.csv", encoding="utf-8")) - 1
        out.append({"algo": algo, "train_seed": int(seed), "checkpoints": cks, "complete": (run / "DONE").exists(), "episodes_logged": n})
    return out


@lru_cache(maxsize=64)
def cached_policy(algo, train_seed, checkpoint):
    path = LUNAR_RUNS / f"{algo}_s{train_seed}" / "checkpoints" / f"ep{checkpoint:03d}.pt"
    if not path.exists():
        raise HTTPException(404, f"No existe el checkpoint {path.name} para {algo} semilla {train_seed}")
    net, _ = load_policy(path)
    return net


@lru_cache(maxsize=16)
def cached_ppo(scenario, seed):
    from stable_baselines3 import PPO
    path = INVENTORY_DIR / "ppo" / f"{scenario}_s{seed}" / "model.zip"
    if not path.exists():
        raise HTTPException(404, f"No existe el modelo PPO para el escenario {scenario} semilla {seed}")
    return PPO.load(path, device="cpu")


@app.get("/api/status")
def status():
    runs = lunar_runs()
    ppo = []
    for sc in SCENARIOS:
        for sd in (0, 1, 2):
            ppo.append({"scenario": sc, "seed": sd, "available": (INVENTORY_DIR / "ppo" / f"{sc}_s{sd}" / "model.zip").exists()})
    return {
        "lunar_runs": runs,
        "lunar_evaluated": (LUNAR_RESULTS / "final_summary_by_algo.csv").exists(),
        "ppo_models": ppo,
        "inventory_evaluated": (INV_RESULTS / "summary_pooled.csv").exists(),
    }


class LunarRunRequest(BaseModel):
    algo: str = Field("dqn", pattern="^(dqn|ddqn|aleatorio)$")
    train_seed: int = 0
    checkpoint: int = 600
    env_seed: int = Field(10_000, ge=0)


def lunar_episode(req: LunarRunRequest):
    env = make_env()
    try:
        if req.algo == "aleatorio":
            r = random_episode(env, req.env_seed, np.random.default_rng(req.env_seed), record=True)
        else:
            net = cached_policy(req.algo, req.train_seed, req.checkpoint)
            r = greedy_episode(net, env, req.env_seed, record=True)
        r["terrain"] = terrain(env)
    finally:
        env.close()
    r.update({"algo": req.algo, "train_seed": req.train_seed if req.algo != "aleatorio" else None,
              "checkpoint": req.checkpoint if req.algo != "aleatorio" else None, "kind": "inferencia"})
    return compact(r)


@app.post("/api/lunar/run")
def lunar_run(req: LunarRunRequest):
    return lunar_episode(req)


class LunarCompareRequest(BaseModel):
    train_seed: int = 0
    checkpoint: int = 600
    env_seed: int = Field(10_000, ge=0)


@app.post("/api/lunar/compare")
def lunar_compare(req: LunarCompareRequest):
    return {
        algo: lunar_episode(LunarRunRequest(algo=algo, train_seed=req.train_seed, checkpoint=req.checkpoint, env_seed=req.env_seed))
        for algo in ("dqn", "ddqn")
    }


@app.get("/api/lunar/replays")
def lunar_replays():
    if not LUNAR_REPLAYS.exists():
        return []
    return sorted(p.stem for p in LUNAR_REPLAYS.glob("*.json"))


@app.get("/api/lunar/replays/{name}")
def lunar_replay(name: str):
    p = LUNAR_REPLAYS / f"{Path(name).name}.json"
    if not p.exists():
        raise HTTPException(404, "Episodio registrado no disponible")
    return read_json(p)


def moving_curves():
    rows = []
    for run in lunar_runs():
        p = LUNAR_RUNS / f"{run['algo']}_s{run['train_seed']}" / "episodes.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["ma100"] = df["return"].rolling(100, min_periods=1).mean()
        df["success_ma100"] = df["success"].astype(float).rolling(100, min_periods=1).mean()
        df["algo"] = run["algo"]
        df["train_seed"] = run["train_seed"]
        rows.append(df)
    if not rows:
        return None
    return pd.concat(rows, ignore_index=True)


@app.get("/api/lunar/results")
def lunar_results():
    curves = moving_curves()
    agg = None
    if curves is not None:
        g = curves.groupby(["algo", "episode"]).agg(
            ret_mean=("return", "mean"), ret_std=("return", "std"), ma_mean=("ma100", "mean"), ma_std=("ma100", "std"),
            ma_min=("ma100", "min"), ma_max=("ma100", "max"), q_mean=("mean_q_max", "mean"), q_std=("mean_q_max", "std"),
            loss_mean=("loss", "mean"), eps=("epsilon", "mean"), len_mean=("length", "mean"),
            success_ma=("success_ma100", "mean"), target_mean=("batch_target", "mean"), runs=("train_seed", "nunique"),
        ).reset_index()
        agg = json.loads(g.to_json(orient="records"))
    probes = []
    for run in LUNAR_RUNS.glob("*/probes.csv") if LUNAR_RUNS.exists() else []:
        df = pd.read_csv(run)
        df["algo"], df["train_seed"] = run.parent.name.rsplit("_s", 1)
        probes.append(df)
    probe_summary = None
    if probes:
        pdf = pd.concat(probes)
        pdf["q_matched"] = pdf["mean_g"] + pdf["q_bias"]
        ps = pdf.groupby(["algo", "episode"]).agg(q_bias=("q_bias", "mean"), q_bias_std=("q_bias", "std"),
                                                     mean_q=("q_matched", "mean"), mean_g=("mean_g", "mean"),
                                                     ret=("return", "mean")).reset_index()
        probe_summary = json.loads(ps.to_json(orient="records"))
    return {
        "runs": lunar_runs(),
        "curves": agg,
        "probes": probe_summary,
        "final_by_algo": records(LUNAR_RESULTS / "final_summary_by_algo.csv"),
        "final_by_run": records(LUNAR_RESULTS / "final_summary_by_run.csv"),
        "checkpoints": records(LUNAR_RESULTS / "checkpoint_summary.csv"),
        "training": records(LUNAR_RESULTS / "training_summary.csv"),
        "tests": read_json(LUNAR_RESULTS / "statistical_tests.json"),
        "config": DQNConfig().to_dict(),
    }


@app.get("/api/lunar/training/{algo}/{seed}")
def lunar_training(algo: str, seed: int):
    p = LUNAR_RUNS / f"{Path(algo).name}_s{seed}" / "episodes.csv"
    data = records(p)
    if data is None:
        raise HTTPException(404, "Entrenamiento no disponible")
    return data


@app.get("/api/inventory/scenarios")
def inventory_scenarios():
    tuned = read_json(INV_RESULTS / "ss_tuned.json")
    return {
        "scenarios": [{"id": k, "label": SCENARIO_LABELS[k], "lambdas": v} for k, v in SCENARIOS.items()],
        "defaults": InventoryParams().to_dict(),
        "ss_tuned": tuned["best"] if tuned else None,
        "days": DAY_NAMES,
    }


class InventoryRequest(BaseModel):
    scenario: str = "estable"
    policy: str = Field("PPO", pattern="^(PPO|sS)$")
    seed: int = Field(900_000, ge=0)
    ppo_seed: int = 0
    s: int | None = Field(None, ge=0)
    S: int | None = Field(None, ge=0)
    price: float | None = Field(None, ge=0, allow_inf_nan=False)
    unit_cost: float | None = Field(None, ge=0, allow_inf_nan=False)
    holding_cost: float | None = Field(None, ge=0, allow_inf_nan=False)
    order_cost: float | None = Field(None, ge=0, allow_inf_nan=False)
    stockout_penalty: float | None = Field(None, ge=0, allow_inf_nan=False)
    lambdas: list[float] | None = None


ECON_FIELDS = ("price", "unit_cost", "holding_cost", "order_cost", "stockout_penalty")


def build_params(req: InventoryRequest):
    if req.scenario not in SCENARIOS:
        raise HTTPException(400, "Escenario desconocido")
    base = InventoryParams(scenario=req.scenario)
    p = InventoryParams(scenario=req.scenario)
    changes = []
    for f in ECON_FIELDS:
        v = getattr(req, f)
        if v is not None and abs(v - getattr(base, f)) > 1e-9:
            setattr(p, f, float(v))
            changes.append({"field": f, "training": getattr(base, f), "current": float(v)})
    if req.lambdas is not None:
        if len(req.lambdas) != 7 or any(not 0 <= l <= 200 for l in req.lambdas):
            raise HTTPException(400, "Se requieren 7 tasas de demanda entre 0 y 200")
        if list(map(float, req.lambdas)) != list(map(float, base.lambdas)):
            p.lambdas = [float(l) for l in req.lambdas]
            changes.append({"field": "lambdas", "training": base.lambdas, "current": p.lambdas})
    if p.salvage_value != p.unit_cost:
        p.salvage_value = p.unit_cost
    return p, changes


def inventory_episode(req: InventoryRequest, policy_name: str):
    p, changes = build_params(req)
    env = InventoryEnv(p)
    tuned = read_json(INV_RESULTS / "ss_tuned.json")
    if policy_name == "PPO":
        pol = PPOPolicy(cached_ppo(req.scenario, req.ppo_seed))
        detail = {"model": f"PPO entrenado en '{req.scenario}', semilla {req.ppo_seed}"}
    else:
        if (req.s is None) != (req.S is None):
            raise HTTPException(400, "Indica ambos umbrales s y S")
        if req.s is not None and req.S is not None:
            s, S = req.s, req.S
            origin = "definido por el usuario"
        elif tuned:
            s, S = tuned["best"][req.scenario]["s"], tuned["best"][req.scenario]["S"]
            origin = "ajustado con semillas de calibración"
        else:
            raise HTTPException(409, "La política (s, S) aún no ha sido ajustada")
        if not s < S <= p.capacity:
            raise HTTPException(400, f"Los umbrales deben cumplir 0 ≤ s < S ≤ {p.capacity}")
        pol = SSPolicy(s, S)
        detail = {"s": s, "S": S, "origin": origin}
    r = run_episode(pol, env, req.seed, record=True)
    r["policy"] = policy_name
    r["detail"] = detail
    r["params"] = p.to_dict()
    warnings = []
    if policy_name == "PPO" and changes:
        warnings.append("Los parámetros difieren de las condiciones de entrenamiento del modelo PPO; el agente no fue entrenado para este escenario.")
    if policy_name == "sS" and changes and detail.get("origin", "").startswith("ajustado"):
        warnings.append("Los parámetros difieren de los usados para ajustar (s, S).")
    r["changes"] = changes
    r["warnings"] = warnings
    return r


@app.post("/api/inventory/simulate")
def inventory_simulate(req: InventoryRequest):
    return inventory_episode(req, req.policy)


@app.post("/api/inventory/compare")
def inventory_compare(req: InventoryRequest):
    return {"PPO": inventory_episode(req, "PPO"), "sS": inventory_episode(req, "sS")}


@app.get("/api/inventory/results")
def inventory_results():
    ppo_curves = []
    for p in (INVENTORY_DIR / "ppo").glob("*/training.csv") if (INVENTORY_DIR / "ppo").exists() else []:
        df = pd.read_csv(p)
        sc, sd = p.parent.name.rsplit("_s", 1)
        df["bucket"] = (df["timesteps"] // 20_000) * 20_000
        g = df.groupby("bucket")["profit"].mean().reset_index()
        g["scenario"], g["seed"] = sc, int(sd)
        ppo_curves.append(g)
    return {
        "summary": records(INV_RESULTS / "summary_by_policy.csv"),
        "pooled": records(INV_RESULTS / "summary_pooled.csv"),
        "tests": read_json(INV_RESULTS / "statistical_tests.json"),
        "ss_tuned": read_json(INV_RESULTS / "ss_tuned.json"),
        "training": records(INV_RESULTS / "ppo_training_summary.csv"),
        "curves": json.loads(pd.concat(ppo_curves).to_json(orient="records")) if ppo_curves else None,
    }


@app.get("/api/export")
def export_list():
    return [{"id": k, "available": v.exists()} for k, v in EXPORTS.items()]


@app.get("/api/export/{name}.csv")
def export_csv(name: str):
    p = EXPORTS.get(name)
    if p is None or not p.exists():
        raise HTTPException(404, "Archivo no disponible")
    return FileResponse(p, media_type="text/csv", filename=f"{name}.csv")


DIST = ROOT / "frontend" / "dist"
if (DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
