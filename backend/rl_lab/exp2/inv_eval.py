import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

from rl_lab.exp2.common import INV2, INV_VARIANTS, atomic_write_json, variant_params
from rl_lab.inventory import dp
from rl_lab.inventory.env import InventoryParams
from rl_lab.inventory.v2 import (
    CALIBRATION_SEEDS, TEST_SEEDS, TRACE_SEEDS, VALIDATION_SEEDS, DPPolicy, FixedSS, HorizonSS, MultiPPO, MultiRandom,
    MultiSS, PPOBatch, RandomRule, WeeklySS, calibrate_fixed, calibrate_horizon, calibrate_multi, calibrate_weekly,
    evaluate, evaluate_multi, sample_multi_sequences, sample_sequences,
)
from rl_lab.paths import INVENTORY_DIR

RULES = INV2 / "reglas"
DPDIR = INV2 / "dp"
VAL = INV2 / "validacion"
TEST = INV2 / "prueba"
TRACES = INV2 / "trazas"
RULE_VARIANTS = ["estable", "estacional", "alta", "estacional_inicio_aleatorio", "estacional_entrega1", "estacional_entrega3"]


def lead(variant):
    return INV_VARIANTS[variant].get("lead_time", 0)


def is_multi(variant):
    return INV_VARIANTS[variant]["kind"] == "multi"


def seqs_for(variant, seeds):
    if is_multi(variant):
        return sample_multi_sequences(seeds)
    return sample_sequences(variant_params(variant), seeds)


def run_policy(variant, pol, seqs, record=False):
    if is_multi(variant):
        return evaluate_multi(pol, seqs, record)
    return evaluate(pol, variant_params(variant), seqs, lead(variant), record)


def calibrate(variant):
    RULES.mkdir(parents=True, exist_ok=True)
    out = RULES / f"{variant}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    seqs = seqs_for(variant, CALIBRATION_SEEDS)
    if is_multi(variant):
        fixed, h1 = calibrate_multi(seqs, weekly=False)
        weekly, h2 = calibrate_multi(seqs, weekly=True)
        res = {"sS_fija": fixed.describe(), "sS_semanal": weekly.describe(),
               "calibracion_fija": h1.to_dict("records"), "calibracion_semanal": h2.to_dict("records")}
    else:
        p = variant_params(variant)
        L = lead(variant)
        fixed, grid = calibrate_fixed(p, seqs, L)
        grid.to_csv(RULES / f"grid_fija_{variant}.csv", index=False)
        weekly, hist = calibrate_weekly(p, seqs, fixed, L)
        horizon, hgrid = calibrate_horizon(p, seqs, weekly, L)
        hgrid.to_csv(RULES / f"grid_horizonte_{variant}.csv", index=False)
        res = {"sS_fija": fixed.describe(), "sS_semanal": weekly.describe(), "sS_horizonte": horizon.describe(),
               "calibracion_semanal": hist.to_dict("records"),
               "beneficio_calibracion": {"sS_fija": float(grid["mean_profit"].max()), "sS_semanal": float(hist["mean_profit"].iloc[-1]),
                                         "sS_horizonte": float(hgrid["mean_profit"].max())}}
    res.update({"variant": variant, "semillas": [CALIBRATION_SEEDS[0], CALIBRATION_SEEDS[-1]], "segundos": time.perf_counter() - t0,
                "fecha": datetime.now().isoformat(timespec="seconds")})
    atomic_write_json(out, res)
    return res


def rule_policies(variant):
    r = calibrate(variant)
    if is_multi(variant):
        return {"aleatoria": MultiRandom(7), "sS_fija": MultiSS(r["sS_fija"]["s"], r["sS_fija"]["S"]),
                "sS_semanal": MultiSS(r["sS_semanal"]["s"], r["sS_semanal"]["S"])}
    return {"aleatoria": RandomRule(7), "sS_fija": FixedSS(r["sS_fija"]["s"], r["sS_fija"]["S"]),
            "sS_semanal": WeeklySS(r["sS_semanal"]["s_w"], r["sS_semanal"]["S_w"]),
            "sS_horizonte": HorizonSS(r["sS_horizonte"]["s_w"], r["sS_horizonte"]["S_w"], r["sS_horizonte"]["alpha"])}


def dp_tables(scenario, starts=(0,)):
    DPDIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    p = InventoryParams(scenario=scenario)
    summary_path = DPDIR / f"{scenario}.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for s in starts:
        f = DPDIR / f"{scenario}_inicio{s}.npz"
        if not f.exists():
            t0 = time.perf_counter()
            sol = dp.solve(p, start_weekday=s)
            np.savez_compressed(f, V=sol["V"], policy=sol["policy"], Q=sol["Q"].astype(np.float32))
            summary[str(s)] = {"beneficio_esperado_optimo": dp.expected_optimal(p, sol), "segundos": time.perf_counter() - t0,
                               "V0_por_inventario_inicial": {int(i): float(sol["V"][0, i]) for i in range(p.initial_min, p.initial_max + 1)}}
            atomic_write_json(summary_path, summary)
        tables[s] = np.load(f)["policy"]
    return tables, summary


def ppo_runs():
    runs = []
    for d in sorted(INV2.rglob("DONE")):
        run = d.parent
        if (run / "model.zip").exists() and "_incompleto_" not in str(run) and not run_id(run).startswith("real/"):
            meta = json.loads((run / "config.json").read_text(encoding="utf-8"))
            runs.append((run, meta))
    return runs


def run_id(run):
    return run.relative_to(INV2).as_posix()


def load_ppo(path, variant):
    m = PPO.load(path, device="cpu")
    return MultiPPO(m) if is_multi(variant) else PPOBatch(m, variant_params(variant).obs_mode)


def checkpoints(run):
    return sorted(run.glob("checkpoints/ckpt_*.zip"))


def validate_all():
    VAL.mkdir(parents=True, exist_ok=True)
    sel_path = VAL / "seleccion_ppo.json"
    selection = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.exists() else {}
    cache = {}
    for run, meta in ppo_runs():
        rid = run_id(run)
        if rid in selection:
            continue
        v = meta["variant"]
        if v not in cache:
            cache[v] = seqs_for(v, VALIDATION_SEEDS)
        rows = []
        for ck in checkpoints(run):
            step = int(ck.stem.split("_")[1])
            df = run_policy(v, load_ppo(ck, v), cache[v])
            rows.append({"run": rid, "variant": v, "seed": meta["seed"], "checkpoint_step": step, "mean_profit": df["profit"].mean(),
                         "std_profit": df["profit"].std(), "service_level": df["service_level"].mean(), "n": len(df)})
        t = pd.DataFrame(rows)
        t.to_csv(VAL / f"{rid.replace('/', '__')}.csv", index=False)
        best = t.iloc[int(np.argmax(t["mean_profit"].values))]
        final_step = int(t["checkpoint_step"].max())
        selection[rid] = {"variant": v, "seed": meta["seed"], "checkpoint_step": int(best.checkpoint_step),
                          "val_mean_profit": float(best.mean_profit), "final_step": final_step,
                          "final_val_mean_profit": float(t.loc[t.checkpoint_step == final_step, "mean_profit"].iloc[0]),
                          "seleccionado_en": datetime.now().isoformat(timespec="seconds"),
                          "semillas_validacion": [VALIDATION_SEEDS[0], VALIDATION_SEEDS[-1]]}
        atomic_write_json(sel_path, selection)
    return selection


def ckpt_path(run, step):
    return run / "checkpoints" / f"ckpt_{step:07d}.zip"


def test_variant(variant, prefixes=("ppo/",), include_dp=True, include_hist=False):
    TEST.mkdir(parents=True, exist_ok=True)
    selection = json.loads((VAL / "seleccion_ppo.json").read_text(encoding="utf-8"))
    seqs = seqs_for(variant, TEST_SEEDS)
    frames = []

    def add(df, policy, family, **kw):
        df = df.copy()
        df.insert(0, "policy", policy)
        df.insert(1, "family", family)
        for k, val in kw.items():
            df[k] = val
        frames.append(df)

    rule_src = {"estacional_sin_semana": "estacional", "estacional_inicio_aleatorio_sin_semana": "estacional_inicio_aleatorio"}.get(variant, variant)
    for name, pol in rule_policies(rule_src).items():
        add(run_policy(variant, pol, seqs), name, "regla" if name != "aleatoria" else "aleatoria")
    params = None if is_multi(variant) else variant_params(variant)
    if include_dp and params is not None and lead(variant) == 0:
        starts = range(7) if params.random_start else (0,)
        tables, _ = dp_tables(params.scenario, starts)
        add(run_policy(variant, DPPolicy(tables), seqs), "PD_optima", "optimo")
    for rid, s in sorted(selection.items()):
        if s["variant"] != variant or not any(rid.startswith(p) for p in prefixes):
            continue
        run = INV2 / rid
        group = rid.rsplit("/", 1)[0]
        for kind, step in (("seleccionado", s["checkpoint_step"]), ("final", s["final_step"])):
            df = run_policy(variant, load_ppo(ckpt_path(run, step), variant), seqs)
            add(df, f"PPO_{kind}", "ppo", ppo_seed=s["seed"], checkpoint_step=step, run=rid, grupo=group)
    if include_hist and params is not None and variant in ("estable", "estacional", "alta"):
        for sd in (0, 1, 2):
            path = INVENTORY_DIR / "ppo" / f"{variant}_s{sd}" / "model.zip"
            if path.exists():
                m = PPO.load(path, device="cpu")

                class Hist:
                    def act(self, sim, m=m):
                        a, _ = m.predict(sim.obs("full")[:, :3], deterministic=True)
                        return np.asarray(a, dtype=np.int64) * sim.p.order_step
                add(run_policy(variant, Hist(), seqs), "PPO_historico", "ppo_historico", ppo_seed=sd, run=f"historico/{variant}_s{sd}")
    out = pd.concat(frames, ignore_index=True)
    out["variant"] = variant
    out.to_csv(TEST / f"episodios_{variant}.csv", index=False)
    return out


def traces(variant):
    TRACES.mkdir(parents=True, exist_ok=True)
    selection = json.loads((VAL / "seleccion_ppo.json").read_text(encoding="utf-8"))
    seqs = seqs_for(variant, TRACE_SEEDS)
    pols = dict(rule_policies(variant))
    pols.pop("aleatoria")
    params = variant_params(variant)
    if not is_multi(variant) and lead(variant) == 0:
        starts = range(7) if params.random_start else (0,)
        pols["PD_optima"] = DPPolicy(dp_tables(params.scenario, starts)[0])
    sel = [(rid, s) for rid, s in selection.items() if s["variant"] == variant and rid.startswith("ppo/") and s["seed"] == 0]
    if sel:
        rid, s = sel[0]
        pols["PPO"] = load_ppo(ckpt_path(INV2 / rid, s["checkpoint_step"]), variant)
    out = {}
    for name, pol in pols.items():
        df, days = run_policy(variant, pol, seqs, record=True)
        for j, seed in enumerate(TRACE_SEEDS):
            out[f"{name}_{seed}"] = {
                "policy": name, "seed": int(seed), "profit": float(df["profit"].iloc[j]),
                "days": [{k: (v[j].tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()} for d in days]}
    atomic_write_json(TRACES / f"{variant}.json", out)


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["calibrar", "pd", "validar", "probar", "trazas"])
    ap.add_argument("--variantes", nargs="*", default=None)
    a = ap.parse_args()
    if a.etapa == "calibrar":
        for v in a.variantes or RULE_VARIANTS + ["multiproducto"]:
            r = calibrate(v)
            print(v, {k: r[k] for k in r if k.startswith("sS_")}, flush=True)
    elif a.etapa == "pd":
        for sc in ("estable", "estacional", "alta"):
            _, s = dp_tables(sc)
            print(sc, s["0"]["beneficio_esperado_optimo"], flush=True)
        _, s = dp_tables("estacional", range(7))
        print("estacional por dia inicial", {k: round(v["beneficio_esperado_optimo"], 2) for k, v in s.items()})
    elif a.etapa == "validar":
        sel = validate_all()
        print(f"{len(sel)} modelos con seleccion registrada", flush=True)
    elif a.etapa == "probar":
        for v in a.variantes or ["estable", "estacional", "alta"]:
            df = test_variant(v, include_hist=True)
            print(df.groupby("policy")["profit"].mean().round(2).to_dict(), flush=True)
    elif a.etapa == "trazas":
        for v in a.variantes or ["estable", "estacional", "alta"]:
            traces(v)


if __name__ == "__main__":
    main()
