import json

import numpy as np

from rl_lab.exp2.common import EXP2, atomic_write_json
from rl_lab.inventory.train_ppo import PPO_CONFIG
from rl_lab.lunar.agent import DQNConfig

LUNAR_SPACE = {"lr": [1e-4, 2.5e-4, 5e-4, 1e-3], "gamma": [0.98, 0.99, 0.995], "batch_size": [64, 128, 256],
               "target_update_steps": [250, 500, 1000, 2500], "eps_decay": [0.98, 0.99, 0.995]}
PPO_SPACE = {"learning_rate": [1e-4, 3e-4, 1e-3], "gamma": [0.95, 0.99, 0.995], "gae_lambda": [0.9, 0.95, 0.98],
             "clip_range": [0.1, 0.2, 0.3], "batch_size": [64, 128, 256, 512], "n_steps": [256, 512, 1024]}
N_CONFIGS = 10
SEARCH_SEEDS = [1000, 1001, 1002]
REVALIDATION_SEEDS = [2000, 2001, 2002, 2003, 2004]
LUNAR_SEARCH_EPISODES = 300
PPO_SEARCH_STEPS = 200_000
PPO_SEARCH_VARIANT = "estacional"
LUNAR_HPO_VAL_SEEDS = list(range(2_100_000, 2_100_050))


def sample(space, original, n, seed):
    rng = np.random.default_rng(seed)
    configs = [{"id": "c00", "origen": "configuracion_original", **{k: original[k] for k in space}}]
    seen = {json.dumps(configs[0], sort_keys=True)}
    while len(configs) < n:
        c = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = json.dumps({"id": "x", "origen": "x", **c}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        configs.append({"id": f"c{len(configs):02d}", "origen": "busqueda_aleatoria", **c})
    return configs


def configs():
    path = EXP2 / "hpo" / "configs.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    d = DQNConfig().to_dict()
    data = {"lunar": sample(LUNAR_SPACE, d, N_CONFIGS, 2026), "ppo": sample(PPO_SPACE, PPO_CONFIG, N_CONFIGS, 2027),
            "lunar_space": LUNAR_SPACE, "ppo_space": PPO_SPACE, "search_seeds": SEARCH_SEEDS,
            "revalidation_seeds": REVALIDATION_SEEDS, "lunar_search_episodes": LUNAR_SEARCH_EPISODES,
            "ppo_search_steps": PPO_SEARCH_STEPS, "ppo_search_variant": PPO_SEARCH_VARIANT,
            "metodo": "busqueda aleatoria de 9 configuraciones mas la original, semilla del muestreo 2026 y 2027"}
    atomic_write_json(path, data)
    return data


def overrides(cfg):
    return {k: v for k, v in cfg.items() if k not in ("id", "origen")}


if __name__ == "__main__":
    print(json.dumps(configs(), indent=1))
