import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rl_lab.exp2.common import INV2, INV_VARIANTS, LUNAR2, STATS_DIR, variant_params
from rl_lab.exp2.lunar_eval import CONDITIONS, TEST_SEEDS as LUNAR_TEST_SEEDS, make_env
from rl_lab.inventory.env import DAY_NAMES
from rl_lab.inventory.v2 import TEST_SEEDS as INV_TEST_SEEDS, DPPolicy, PPOBatch, evaluate
from rl_lab.lunar.agent import load_policy
from rl_lab.lunar.common import PAD_HALF_WIDTH, classify, snapshot, terrain
from rl_lab.lunar.evaluate import compact
from rl_lab.paths import LUNAR_RUNS

router = APIRouter(prefix="/api/v2")
STATS = STATS_DIR
SIM_VARIANTS = ["estable", "estacional", "alta", "estacional_inicio_aleatorio", "estacional_entrega1", "estacional_entrega3"]


def read_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def lunar_selection():
    return read_json(LUNAR2 / "evaluacion" / "seleccion_principal.json") or {}


def ppo_selection():
    return read_json(INV2 / "validacion" / "seleccion_ppo.json") or {}


@router.get("/estado")
def estado():
    runs = []
    sel = lunar_selection()
    for origen, root in (("v2", LUNAR2 / "runs"), ("historico", LUNAR_RUNS)):
        for d in sorted(Path(root).glob("*_s*")):
            if (d / "DONE").exists():
                algo, seed = d.name.rsplit("_s", 1)
                cks = sorted(int(p.stem[2:]) for p in (d / "checkpoints").glob("ep*.pt"))
                runs.append({"origen": origen, "algo": algo, "train_seed": int(seed), "checkpoints": cks,
                             "seleccionado": sel.get(d.name, {}).get("checkpoint") if origen == "v2" else None})
    ppo = [{"run": rid, "variant": s["variant"], "seed": s["seed"], "checkpoint_step": s["checkpoint_step"], "final_step": s["final_step"]}
           for rid, s in ppo_selection().items() if rid.startswith("ppo/")]
    return {"lunar_runs": runs, "condiciones": {k: {"viento": v["env"].get("wind_power", 0.0) if v["env"].get("enable_wind") else 0.0,
                                                    "turbulencia": v["env"].get("turbulence_power", 0.0) if v["env"].get("enable_wind") else 0.0,
                                                    "masa": v["mass"]} for k, v in CONDITIONS.items()},
            "lunar_semillas_prueba": [LUNAR_TEST_SEEDS[0], LUNAR_TEST_SEEDS[-1]], "ppo_modelos": ppo,
            "variantes_inventario": SIM_VARIANTS, "inventario_semillas_prueba": [INV_TEST_SEEDS[0], INV_TEST_SEEDS[-1]],
            "resultados_disponibles": STATS.exists()}


@lru_cache(maxsize=96)
def cached_net(origen, algo, seed, ckpt):
    root = LUNAR2 / "runs" if origen == "v2" else LUNAR_RUNS
    path = root / f"{algo}_s{seed}" / "checkpoints" / f"ep{ckpt:03d}.pt"
    if not path.exists():
        raise HTTPException(404, f"No existe el checkpoint {ckpt} de {algo} semilla {seed} ({origen})")
    return load_policy(path)[0]


class LunarReq(BaseModel):
    algo: str = Field("dqn", pattern="^(dqn|ddqn)$")
    train_seed: int = Field(0, ge=0, le=9)
    checkpoint: str = "seleccionado"
    condition: str = "estandar"
    env_seed: int = Field(3_000_000, ge=0)
    origen: str = Field("v2", pattern="^(v2|historico)$")


def resolve_ckpt(req):
    if req.checkpoint == "seleccionado":
        if req.origen != "v2":
            raise HTTPException(422, "El checkpoint seleccionado por validación solo existe en los modelos v2")
        s = lunar_selection().get(f"{req.algo}_s{req.train_seed}")
        if not s:
            raise HTTPException(404, "La selección por validación todavía no está disponible para ese modelo")
        return int(s["checkpoint"])
    try:
        return int(req.checkpoint)
    except ValueError:
        raise HTTPException(422, "Checkpoint no válido")


def lunar_episode(req: LunarReq):
    if req.condition not in CONDITIONS:
        raise HTTPException(422, f"Condición desconocida: {req.condition}")
    ckpt = resolve_ckpt(req)
    net = cached_net(req.origen, req.algo, req.train_seed, ckpt)
    env = make_env(req.condition)
    obs, info = env.reset(seed=req.env_seed)
    frames, total, main, side = [], 0.0, 0, 0
    term = trunc = False
    while not (term or trunc):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        a = int(q.argmax())
        frames.append(snapshot(env, obs, a, q))
        obs, r, term, trunc, _ = env.step(a)
        total += r
        main += a == 2
        side += a in (1, 3)
        frames[-1]["reward"] = float(r)
        frames[-1]["return"] = float(total)
    out = classify(env, obs, term, trunc)
    ep = {"seed": req.env_seed, "return": total, "length": len(frames), "outcome": out, "landed": out == "aterrizaje",
          "on_pad": out == "aterrizaje" and abs(float(obs[0])) <= PAD_HALF_WIDTH, "success": total >= 200, "frames": frames,
          "final": snapshot(env, obs, None, None), "terrain": terrain(env), "algo": req.algo, "checkpoint": ckpt,
          "train_seed": req.train_seed, "kind": "inferencia", "origen": req.origen, "condition": req.condition,
          "main_engine_steps": int(main), "side_engine_steps": int(side), "fuel_proxy": 0.3 * main + 0.03 * side,
          "physics": {"viento": float(getattr(env.unwrapped, "wind_power", 0.0)) if env.unwrapped.enable_wind else 0.0,
                      "turbulencia": float(getattr(env.unwrapped, "turbulence_power", 0.0)) if env.unwrapped.enable_wind else 0.0,
                      **{k: float(v) for k, v in info.items() if k.startswith("masa") or k.startswith("factor")}}}
    env.close()
    return compact(ep)


@router.post("/lunar/run")
def lunar_run(req: LunarReq):
    return lunar_episode(req)


class LunarCompareReq(BaseModel):
    train_seed: int = Field(0, ge=0, le=9)
    checkpoint: str = "seleccionado"
    condition: str = "estandar"
    env_seed: int = Field(3_000_000, ge=0)
    origen: str = Field("v2", pattern="^(v2|historico)$")


@router.post("/lunar/compare")
def lunar_compare(req: LunarCompareReq):
    return {a: lunar_episode(LunarReq(algo=a, **req.model_dump())) for a in ("dqn", "ddqn")}


class InvReq(BaseModel):
    variant: str = "estacional"
    policies: list[str] = ["sS_fija", "sS_semanal", "PD_optima", "PPO"]
    seed: int = Field(7_000_000, ge=0)
    ppo_seed: int = Field(0, ge=0, le=9)
    initial_inventory: int | None = Field(None, ge=0, le=150)


@lru_cache(maxsize=32)
def cached_ppo(path):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def inv_policy(variant, name, ppo_seed):
    from rl_lab.exp2 import inv_eval
    if name == "PPO":
        rid = f"ppo/{variant}_s{ppo_seed}"
        s = ppo_selection().get(rid)
        if not s:
            raise HTTPException(404, f"No hay modelo PPO v2 seleccionado para {variant} semilla {ppo_seed}")
        return PPOBatch(cached_ppo(str(inv_eval.ckpt_path(INV2 / rid, s["checkpoint_step"]))), variant_params(variant).obs_mode), s["checkpoint_step"]
    if name == "PD_optima":
        p = variant_params(variant)
        if INV_VARIANTS[variant].get("lead_time", 0):
            raise HTTPException(422, "La programación dinámica solo se resolvió para entrega inmediata")
        starts = range(7) if p.random_start else (0,)
        return DPPolicy(inv_eval.dp_tables(p.scenario, starts)[0]), None
    rules = inv_eval.rule_policies(variant)
    if name not in rules:
        raise HTTPException(422, f"Política desconocida: {name}")
    return rules[name], None


@router.post("/inventory/simulate")
def inventory_simulate(req: InvReq):
    if req.variant not in SIM_VARIANTS:
        raise HTTPException(422, f"Variante no disponible: {req.variant}")
    from rl_lab.exp2.inv_eval import lead, seqs_for
    p = variant_params(req.variant)
    seqs = seqs_for(req.variant, [req.seed])
    if req.initial_inventory is not None:
        seqs.init[:] = req.initial_inventory
    out = {"variant": req.variant, "seed": req.seed, "lead_time": lead(req.variant), "start_weekday": int(seqs.start[0]),
           "params": p.to_dict(), "policies": {}}
    for name in req.policies:
        pol, step = inv_policy(req.variant, name, req.ppo_seed)
        df, days = evaluate(pol, p, seqs, lead(req.variant), record=True)
        rows = []
        for d in days:
            r = {k: (v[0].item() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            r["weekday"] = int((seqs.start[0] + r["day"]) % 7)
            r["weekday_name"] = DAY_NAMES[r["weekday"]]
            r["expected_demand"] = float(p.lambdas[r["weekday"]])
            rows.append(r)
        tot = {k: float(df[k].iloc[0]) for k in df.columns if k not in ("seed",)}
        out["policies"][name] = {"totals": tot, "days": rows, "checkpoint_step": step}
    return out


@router.get("/inventory/dp/{scenario}")
def inventory_dp(scenario: str):
    from rl_lab.exp2.inv_eval import dp_tables
    if scenario not in ("estable", "estacional", "alta"):
        raise HTTPException(404, "Escenario desconocido")
    tables, summary = dp_tables(scenario)
    pol = tables[0] * 5
    return {"scenario": scenario, "order_qty": pol[:, :121].tolist(), "inventory_max_shown": 120,
            "expected_optimal": summary["0"]["beneficio_esperado_optimo"]}


@router.get("/resultados")
def resultados():
    if not STATS.exists():
        return {"disponible": False}
    out = {"disponible": True, "archivos": sorted(p.name for p in STATS.glob("*.csv"))}
    for name in ("lunar_prueba_resumen", "lunar_comparaciones", "inventario_prueba_resumen", "inventario_comparaciones",
                 "inventario_ablacion", "inventario_extensiones", "lunar_robustez_resumen", "datos_reales_resumen",
                 "q_onpolicy_v2_historico_resumen", "lunar_entrenamiento_estabilidad"):
        f = STATS / f"{name}.csv"
        if f.exists():
            out[name] = json.loads(pd.read_csv(f).to_json(orient="records"))
    return out


@router.get("/export/{name}.csv")
def export(name: str):
    f = STATS / f"{name}.csv"
    if not f.exists() or f.parent != STATS:
        raise HTTPException(404, "Archivo no disponible")
    return FileResponse(f, media_type="text/csv", filename=f"{name}.csv")
