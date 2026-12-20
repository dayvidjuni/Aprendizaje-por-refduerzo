import json
import sys

from rl_lab.exp2.common import EXP2, INV2, LUNAR2
from rl_lab.exp2 import hpo

PY = sys.executable
MAIN_SEEDS_STAGE1 = [0, 1, 2, 3, 4]
MAIN_SEEDS_STAGE2 = [5, 6, 7, 8, 9]
MAIN_INV = ["estable", "estacional", "alta"]
ABLATION = ["estacional_sin_semana", "estacional_inicio_aleatorio", "estacional_inicio_aleatorio_sin_semana"]
EXTENSIONS = ["estacional_entrega1", "estacional_entrega3", "multiproducto"]


def done_file(path, expected=None):
    return {"file": str(path), "expected": expected}


def ppo_job(variant, seed, steps=600_000, out=None, overrides=None, group="ppo"):
    out = out or INV2 / "ppo" / f"{variant}_s{seed}"
    cmd = [PY, "-m", "rl_lab.exp2.inv_train", "--variant", variant, "--seed", str(seed), "--timesteps", str(steps),
           "--out", str(out)]
    if overrides:
        cmd += ["--overrides", json.dumps(overrides)]
    return {"cmd": cmd, "done": done_file(out / "DONE"), "group": group}


def lunar_job(algo, seed, root, episodes=600, overrides=None, group="lunar"):
    cmd = [PY, "-m", "rl_lab.lunar.train", "--algo", algo, "--seed", str(seed), "--episodes", str(episodes), "--root", str(root)]
    if overrides:
        cmd += ["--overrides", json.dumps(overrides)]
    return {"cmd": cmd, "done": done_file(root / f"{algo}_s{seed}" / "DONE", str(episodes)), "group": group}


def build_jobs():
    jobs = {}
    cfgs = hpo.configs()
    for stage, seeds in (("e1", MAIN_SEEDS_STAGE1), ("e2", MAIN_SEEDS_STAGE2)):
        for seed in seeds:
            for v in MAIN_INV:
                jobs[f"P1_ppo_{v}_s{seed}"] = {**ppo_job(v, seed), "phase": f"P1_{stage}"}
            for algo in ("dqn", "ddqn"):
                jobs[f"P2_lunar_{algo}_s{seed}"] = {**lunar_job(algo, seed, LUNAR2 / "runs"), "phase": f"P2_{stage}"}
    for seed in MAIN_SEEDS_STAGE1:
        for v in ABLATION:
            jobs[f"P1_ablacion_{v}_s{seed}"] = {**ppo_job(v, seed), "phase": "P1_ablacion"}
    for c in cfgs["lunar"]:
        for algo in ("dqn", "ddqn"):
            for seed in hpo.SEARCH_SEEDS:
                jobs[f"P4_hpo_lunar_{c['id']}_{algo}_s{seed}"] = {
                    **lunar_job(algo, seed, LUNAR2 / "hpo" / c["id"], hpo.LUNAR_SEARCH_EPISODES, hpo.overrides(c), "lunar_hpo"),
                    "phase": "P4_hpo"}
    for c in cfgs["ppo"]:
        for seed in hpo.SEARCH_SEEDS:
            jobs[f"P4_hpo_ppo_{c['id']}_s{seed}"] = {
                **ppo_job(hpo.PPO_SEARCH_VARIANT, seed, hpo.PPO_SEARCH_STEPS, INV2 / "hpo" / c["id"] / f"{hpo.PPO_SEARCH_VARIANT}_s{seed}",
                          hpo.overrides(c), "ppo_hpo"), "phase": "P4_hpo"}
    for seed in MAIN_SEEDS_STAGE1:
        for v in EXTENSIONS:
            jobs[f"P5_ext_{v}_s{seed}"] = {**ppo_job(v, seed, group="ppo_ext"), "phase": "P5_extensiones"}
    meta = EXP2 / "datos_reales" / "metadatos.json"
    if meta.exists():
        for code in json.loads(meta.read_text(encoding="utf-8"))["productos"]:
            for seed in (0, 1, 2):
                jobs[f"P5_real_{code}_s{seed}"] = {**ppo_job(f"real_{code}", seed, 300_000, INV2 / "real" / f"real_{code}_s{seed}", group="ppo_real"),
                                                   "phase": "P5_datos_reales"}
    extra = EXP2 / "hpo" / "revalidation_jobs.json"
    if extra.exists():
        for jid, spec in json.loads(extra.read_text(encoding="utf-8")).items():
            if spec["kind"] == "lunar":
                jobs[jid] = {**lunar_job(spec["algo"], spec["seed"], EXP2 / spec["root"], 600, spec["overrides"], "lunar"), "phase": "P4_revalidacion"}
            else:
                jobs[jid] = {**ppo_job(spec["variant"], spec["seed"], 600_000, EXP2 / spec["out"], spec["overrides"]), "phase": "P4_revalidacion"}
    return jobs
