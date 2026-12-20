import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_lab.exp2.common import INV2, atomic_write_json, env_info, make_inventory_env
from rl_lab.inventory.env import EpisodeEconomics, ScaledReward
from rl_lab.inventory.train_ppo import PPO_CONFIG
from rl_lab.inventory.v2 import ppo_env_seed_base

TRAIN_METRICS = ["train/policy_gradient_loss", "train/value_loss", "train/entropy_loss", "train/approx_kl",
                 "train/clip_fraction", "train/explained_variance", "train/loss", "train/clip_range", "train/learning_rate"]


class Logger(BaseCallback):
    def __init__(self, scale, ckpt_dir, ckpt_every):
        super().__init__()
        self.scale = scale
        self.rows, self.updates = [], []
        self.t0 = time.perf_counter()
        self.ckpt_dir = ckpt_dir
        self.ckpt_every = ckpt_every
        self.next_ckpt = ckpt_every
        self.saved = []

    def _on_step(self):
        for i, info in enumerate(self.locals["infos"]):
            ep = info.get("episode")
            if ep:
                e = info.get("economics", {})
                row = {"timesteps": self.num_timesteps, "env_index": i, "scaled_return": ep["r"], "length": ep["l"],
                       "wall_time": time.perf_counter() - self.t0}
                row.update({k: v for k, v in e.items() if k != "days"})
                self.rows.append(row)
        return True

    def _record_update(self):
        vals = self.model.logger.name_to_value
        if any(k in vals for k in TRAIN_METRICS):
            r = {"timesteps": self.num_timesteps}
            r.update({k.split("/")[1]: float(vals[k]) for k in TRAIN_METRICS if k in vals})
            self.updates.append(r)

    def _on_rollout_start(self):
        self._record_update()

    def _on_rollout_end(self):
        if self.num_timesteps >= self.next_ckpt:
            path = self.ckpt_dir / f"ckpt_{self.num_timesteps:07d}.zip"
            self.model.save(path)
            self.saved.append(self.num_timesteps)
            while self.next_ckpt <= self.num_timesteps:
                self.next_ckpt += self.ckpt_every

    def _on_training_end(self):
        self._record_update()


def train(variant, seed, out, total_timesteps=600_000, overrides=None, ckpt_every=100_000):
    cfg = dict(PPO_CONFIG)
    cfg["total_timesteps"] = int(total_timesteps)
    cfg.update(overrides or {})
    torch.set_num_threads(1)
    out = Path(out)
    if (out / "DONE").exists():
        return out
    if out.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        shutil.move(str(out), str(out.parent / f"_incompleto_{out.name}_{stamp}"))
    out.mkdir(parents=True)
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir()
    check_env(make_inventory_env(variant), warn=True)
    scale = cfg["reward_scale"]

    def fn():
        return Monitor(ScaledReward(EpisodeEconomics(make_inventory_env(variant)), scale))

    venv = DummyVecEnv([fn for _ in range(cfg["n_envs"])])
    model = PPO("MlpPolicy", venv, n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
                learning_rate=cfg["learning_rate"], gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
                clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"], vf_coef=cfg["vf_coef"],
                max_grad_norm=cfg["max_grad_norm"], policy_kwargs={"net_arch": list(cfg["net_arch"])},
                seed=seed, device="cpu", verbose=0)
    base = ppo_env_seed_base(seed)
    venv.seed(base)
    env_seeds = [base + i for i in range(cfg["n_envs"])]
    cb = Logger(scale, ckpt_dir, ckpt_every)
    model.save(ckpt_dir / "ckpt_0000000.zip")
    t0 = time.perf_counter()
    model.learn(total_timesteps=cfg["total_timesteps"], callback=cb)
    elapsed = time.perf_counter() - t0
    model.save(out / "model.zip")
    pd.DataFrame(cb.rows).to_csv(out / "training_episodes.csv", index=False)
    pd.DataFrame(cb.updates).to_csv(out / "ppo_updates.csv", index=False)
    meta = {"variant": variant, "seed": seed, "config": cfg, "requested_timesteps": cfg["total_timesteps"],
            "actual_timesteps": int(model.num_timesteps), "env_seeds": env_seeds, "checkpoints": [0] + cb.saved,
            "observation_space": list(venv.observation_space.shape), "action_space": str(venv.action_space),
            "horizon_terminated": True, "train_seconds": elapsed, "from_scratch": True, **env_info()}
    atomic_write_json(out / "config.json", meta)
    (out / "DONE").write_text(str(model.num_timesteps), encoding="utf-8")
    venv.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--timesteps", type=int, default=600_000)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--overrides", type=str, default="{}")
    p.add_argument("--ckpt-every", type=int, default=100_000)
    a = p.parse_args()
    out = a.out or INV2 / "ppo" / f"{a.variant}_s{a.seed}"
    train(a.variant, a.seed, out, a.timesteps, json.loads(a.overrides), a.ckpt_every)
    print(f"terminado {out}", flush=True)


if __name__ == "__main__":
    main()
