import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import pandas as pd
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_lab.inventory.env import InventoryEnv, InventoryParams, ScaledReward
from rl_lab.paths import INVENTORY_DIR

PPO_CONFIG = {
    "total_timesteps": 600_000,
    "n_envs": 8,
    "n_steps": 512,
    "batch_size": 256,
    "n_epochs": 10,
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "net_arch": [64, 64],
    "reward_scale": 0.01,
}


class EpisodeLogger(BaseCallback):
    def __init__(self, scale):
        super().__init__()
        self.rows = []
        self.scale = scale
        self.t0 = time.perf_counter()

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep:
                self.rows.append(
                    {
                        "timesteps": self.num_timesteps,
                        "profit": ep["r"] / self.scale,
                        "length": ep["l"],
                        "wall_time": time.perf_counter() - self.t0,
                    }
                )
        return True


def make_env_fn(scenario, scale):
    def _f():
        env = InventoryEnv(InventoryParams(scenario=scenario))
        env = ScaledReward(env, scale)
        return Monitor(env)

    return _f


def train(scenario, seed, out_root=INVENTORY_DIR / "ppo", total_timesteps=None):
    cfg = dict(PPO_CONFIG)
    if total_timesteps:
        cfg["total_timesteps"] = total_timesteps
    torch.set_num_threads(1)
    params = InventoryParams(scenario=scenario)
    check_env(InventoryEnv(params), warn=True)
    out = Path(out_root) / f"{scenario}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    venv = DummyVecEnv([make_env_fn(scenario, cfg["reward_scale"]) for _ in range(cfg["n_envs"])])
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=cfg["n_steps"],
        batch_size=cfg["batch_size"],
        n_epochs=cfg["n_epochs"],
        learning_rate=cfg["learning_rate"],
        gamma=cfg["gamma"],
        gae_lambda=cfg["gae_lambda"],
        clip_range=cfg["clip_range"],
        ent_coef=cfg["ent_coef"],
        vf_coef=cfg["vf_coef"],
        max_grad_norm=cfg["max_grad_norm"],
        policy_kwargs={"net_arch": cfg["net_arch"]},
        seed=seed,
        device="cpu",
        verbose=0,
    )
    # PPO's constructor seeds the vector environment; set the intended seeds after it.
    env_seeds = venv.seed(seed * 1000)
    cb = EpisodeLogger(cfg["reward_scale"])
    t0 = time.perf_counter()
    model.learn(total_timesteps=cfg["total_timesteps"], callback=cb)
    elapsed = time.perf_counter() - t0
    model.save(out / "model.zip")
    pd.DataFrame(cb.rows).to_csv(out / "training.csv", index=False)
    meta = {
        "scenario": scenario,
        "seed": seed,
        "config": cfg,
        "actual_timesteps": model.num_timesteps,
        "env_seeds": env_seeds,
        "observation": ["inventory_fraction", "weekday_sin", "weekday_cos", "remaining_fraction"],
        "horizon_terminated": True,
        "params": params.to_dict(),
        "train_seconds": elapsed,
        "stable_baselines3": sb3.__version__,
        "torch": torch.__version__,
        "gymnasium": gym.__version__,
        "python": platform.python_version(),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    venv.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="estable")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--root", type=Path, default=INVENTORY_DIR / "ppo")
    a = p.parse_args()
    out = train(a.scenario, a.seed, out_root=a.root, total_timesteps=a.timesteps)
    print(f"guardado en {out}", flush=True)


if __name__ == "__main__":
    main()
