import json
import os
import platform
import tempfile
from pathlib import Path

from rl_lab.inventory.env import InventoryEnv, InventoryParams
from rl_lab.inventory.v2 import LeadTimeInventoryEnv, MultiProductEnv
from rl_lab.paths import ROOT

EXP2 = ROOT / "experiments_v2"
INV2 = EXP2 / "inventory"
LUNAR2 = EXP2 / "lunar"
FINAL = ROOT / "RESULTADOS_FINALES_IA"
STATS_DIR = EXP2 / "estadisticas"

INV_VARIANTS = {
    "estable": {"kind": "base", "scenario": "estable"},
    "estacional": {"kind": "base", "scenario": "estacional"},
    "alta": {"kind": "base", "scenario": "alta"},
    "estacional_sin_semana": {"kind": "base", "scenario": "estacional", "obs_mode": "no_weekday"},
    "estacional_inicio_aleatorio": {"kind": "base", "scenario": "estacional", "random_start": True},
    "estacional_inicio_aleatorio_sin_semana": {"kind": "base", "scenario": "estacional", "random_start": True, "obs_mode": "no_weekday"},
    "estacional_entrega1": {"kind": "lead", "scenario": "estacional", "lead_time": 1},
    "estacional_entrega3": {"kind": "lead", "scenario": "estacional", "lead_time": 3},
    "multiproducto": {"kind": "multi"},
}

_real_meta = EXP2 / "datos_reales" / "metadatos.json"
if _real_meta.exists():
    for _code in json.loads(_real_meta.read_text(encoding="utf-8"))["productos"]:
        INV_VARIANTS[f"real_{_code}"] = {"kind": "real", "code": _code}


def variant_params(name):
    v = INV_VARIANTS[name]
    if v["kind"] in ("multi", "real"):
        return None
    return InventoryParams(scenario=v["scenario"], obs_mode=v.get("obs_mode", "full"), random_start=v.get("random_start", False))


def make_inventory_env(name):
    v = INV_VARIANTS[name]
    if v["kind"] == "base":
        return InventoryEnv(variant_params(name))
    if v["kind"] == "lead":
        return LeadTimeInventoryEnv(variant_params(name), lead_time=v["lead_time"])
    if v["kind"] == "real":
        from rl_lab.exp2.real_data import EmpiricalEnv
        return EmpiricalEnv(v["code"])
    return MultiProductEnv()


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def env_info():
    import gymnasium
    import numpy
    import stable_baselines3
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__, "numpy": numpy.__version__, "platform": platform.platform(),
            "cpu": platform.processor(), "device": "cpu"}
