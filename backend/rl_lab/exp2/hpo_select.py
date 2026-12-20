import argparse
import json
from datetime import datetime

import pandas as pd

from rl_lab.exp2 import hpo
from rl_lab.exp2.common import EXP2, INV2, LUNAR2, atomic_write_json

HPO = EXP2 / "hpo"


def rank_lunar():
    df = pd.read_csv(HPO / "lunar_busqueda.csv")
    per_seed = df.groupby(["algo", "config", "train_seed"])["return"].mean().reset_index()
    r = per_seed.groupby(["algo", "config"])["return"].agg(["mean", "std", "count"]).reset_index()
    r.to_csv(HPO / "lunar_ranking.csv", index=False)
    return r


def rank_ppo():
    sel = json.loads((INV2 / "validacion" / "seleccion_ppo.json").read_text(encoding="utf-8"))
    rows = [{"config": rid.split("/")[1], "seed": s["seed"], "val_final": s["final_val_mean_profit"]}
            for rid, s in sel.items() if rid.startswith("hpo/")]
    df = pd.DataFrame(rows)
    r = df.groupby("config")["val_final"].agg(["mean", "std", "count"]).reset_index()
    r.to_csv(HPO / "ppo_ranking.csv", index=False)
    return r


def top(r, k=2):
    r = r[r["count"] >= len(hpo.SEARCH_SEEDS)].sort_values("mean", ascending=False)
    return [c for c in r["config"] if c != "c00"][:k], r["config"].tolist()


def make_jobs():
    cfgs = hpo.configs()
    lunar_cfg = {c["id"]: c for c in cfgs["lunar"]}
    ppo_cfg = {c["id"]: c for c in cfgs["ppo"]}
    jobs, decision = {}, {"fecha": datetime.now().isoformat(timespec="seconds"), "criterio": "media de validacion con presupuesto reducido; se excluye c00 porque ya tiene corridas completas"}
    rl = rank_lunar()
    for algo in ("dqn", "ddqn"):
        chosen, order = top(rl[rl.algo == algo])
        decision[f"lunar_{algo}"] = {"revalidar": chosen, "orden_completo": order}
        for cid in chosen:
            for seed in hpo.REVALIDATION_SEEDS:
                jobs[f"P4_reval_lunar_{cid}_{algo}_s{seed}"] = {"kind": "lunar", "algo": algo, "seed": seed,
                                                                "root": f"lunar/reval/{cid}", "overrides": hpo.overrides(lunar_cfg[cid])}
    try:
        rp = rank_ppo()
    except (FileNotFoundError, KeyError):
        rp = None
    n_ppo = len(hpo.configs()["ppo"]) * len(hpo.SEARCH_SEEDS)
    if rp is None or rp["count"].sum() < n_ppo:
        decision["ppo"] = {"revalidar": [], "estado": "busqueda PPO incompleta; se decide cuando termine"}
        chosen = []
    else:
        chosen, order = top(rp)
        decision["ppo"] = {"revalidar": chosen, "orden_completo": order}
    for cid in chosen:
        for v in ("estable", "estacional", "alta"):
            for seed in hpo.REVALIDATION_SEEDS:
                jobs[f"P4_reval_ppo_{cid}_{v}_s{seed}"] = {"kind": "ppo", "variant": v, "seed": seed,
                                                           "out": f"inventory/reval/{cid}/{v}_s{seed}", "overrides": hpo.overrides(ppo_cfg[cid])}
    atomic_write_json(HPO / "decision_busqueda.json", decision)
    atomic_write_json(HPO / "revalidation_jobs.json", jobs)
    return decision


def final_choice():
    out = {"fecha": datetime.now().isoformat(timespec="seconds"), "criterio": "media de validacion del checkpoint seleccionado, presupuesto completo"}
    lsel = {}
    for f in (LUNAR2 / "evaluacion").glob("seleccion_*.json"):
        for run, s in json.loads(f.read_text(encoding="utf-8")).items():
            lsel.setdefault((f.stem.replace("seleccion_", ""), s["algo"]), []).append(s["val_mean_return"])
    for algo in ("dqn", "ddqn"):
        cands = {g: sum(v) / len(v) for (g, a), v in lsel.items() if a == algo}
        out[f"lunar_{algo}"] = {"validacion": cands, "elegida": max(cands, key=cands.get) if cands else None}
    sel = json.loads((INV2 / "validacion" / "seleccion_ppo.json").read_text(encoding="utf-8"))
    for v in ("estable", "estacional", "alta"):
        groups = {}
        for rid, s in sel.items():
            if s["variant"] == v and (rid.startswith("ppo/") or rid.startswith("reval/")):
                g = "principal" if rid.startswith("ppo/") else rid.split("/")[1]
                groups.setdefault(g, []).append(s["val_mean_profit"])
        cands = {g: sum(x) / len(x) for g, x in groups.items()}
        out[f"ppo_{v}"] = {"validacion": cands, "elegida": max(cands, key=cands.get) if cands else None}
    atomic_write_json(HPO / "seleccion_final_hiperparametros.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["revalidar", "final"])
    a = ap.parse_args()
    print(json.dumps(make_jobs() if a.etapa == "revalidar" else final_choice(), indent=1))
