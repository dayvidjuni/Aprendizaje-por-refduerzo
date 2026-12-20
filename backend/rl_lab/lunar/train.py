import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch

from rl_lab.lunar.agent import DQNAgent, DQNConfig
from rl_lab.lunar.common import classify, greedy_episode, make_env, SUCCESS_THRESHOLD
from rl_lab.paths import LUNAR_RUNS

RESUME_EVERY = 25


def run_dir(algo, seed, root=LUNAR_RUNS):
    return Path(root) / f"{algo}_s{seed}"


def save_state(data, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        torch.save(data, path)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def save_checkpoint(agent, cfg, out, episode, seed):
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_state(
        {
            "policy": agent.policy.state_dict(),
            "hidden": list(cfg.hidden),
            "algo": cfg.algo,
            "seed": seed,
            "episode": episode,
            "total_steps": agent.total_steps,
        },
        ckpt_dir / f"ep{episode:03d}.pt",
    )


def probe(agent, cfg, episode, env):
    rows = []
    for i in range(cfg.probe_episodes):
        r = greedy_episode(agent.policy, env, cfg.probe_seed_base + i, cfg.gamma)
        r["episode"] = episode
        rows.append(r)
    return rows


def write_tables(out, episodes, probes):
    pd.DataFrame(episodes).to_csv(out / "episodes.csv", index=False)
    if probes:
        pd.DataFrame(probes).to_csv(out / "probes.csv", index=False)


def train(algo, seed, episodes=None, root=LUNAR_RUNS, resume=True, log_every=10, overrides=None):
    cfg = DQNConfig(algo=algo)
    if episodes is not None:
        cfg.episodes = episodes
    for k, v in (overrides or {}).items():
        setattr(cfg, k, v)
    torch.set_num_threads(1)
    out = run_dir(algo, seed, root)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    state_path = out / "resume_state.pt"
    done_path = out / "DONE"
    if resume and config_path.is_file() and (state_path.is_file() or done_path.is_file()):
        old_config = json.loads(config_path.read_text(encoding="utf-8"))["config"]
        new_config = cfg.to_dict()
        if any(old_config.get(key) != value for key, value in new_config.items() if key != "episodes"):
            raise ValueError("La configuración de la corrida guardada difiere. Usa otro directorio --root.")
    if resume and done_path.is_file():
        completed = int(done_path.read_text(encoding="utf-8"))
        if completed > cfg.episodes:
            raise ValueError(f"La corrida ya contiene {completed} episodios.")
        if completed == cfg.episodes:
            return out
        if not state_path.is_file():
            raise ValueError("Para continuar la corrida se necesita resume_state.pt.")
    agent = DQNAgent(cfg, seed)
    env = make_env()
    probe_env = make_env()
    episode_log, probe_log = [], []
    start_episode = 0
    elapsed_before = 0.0
    if resume and state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=False)
        if s["next_episode"] > cfg.episodes:
            raise ValueError(f"El estado guardado ya contiene {s['next_episode']} episodios.")
        agent.load_full_state(s["agent"])
        episode_log = s["episodes"]
        probe_log = s["probes"]
        start_episode = s["next_episode"]
        elapsed_before = s["elapsed"]
        print(f"[{algo} s{seed}] reanudando desde episodio {start_episode}", flush=True)
    meta = {
        "algo": algo,
        "seed": seed,
        "env": "LunarLander-v3",
        "config": cfg.to_dict(),
        "episode_seed_rule": f"seed * {cfg.episode_seed_stride} + episodio",
        "probe_seeds": [cfg.probe_seed_base + i for i in range(cfg.probe_episodes)],
        "torch": torch.__version__,
        "gymnasium": gym.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "device": "cpu",
        "cpu": platform.processor(),
    }
    done_path.unlink(missing_ok=True)
    config_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    t0 = time.perf_counter()
    if start_episode == 0 and 0 in cfg.checkpoints:
        save_checkpoint(agent, cfg, out, 0, seed)
        probe_log += probe(agent, cfg, 0, probe_env)
    for ep in range(start_episode, cfg.episodes):
        eps = agent.epsilon(ep)
        obs, _ = env.reset(seed=seed * cfg.episode_seed_stride + ep)
        total, length = 0.0, 0
        losses, qmax_list, q_batch, y_batch = [], [], [], []
        q0 = None
        terminated = truncated = False
        while not (terminated or truncated):
            action, q = agent.act(obs, eps)
            if q0 is None:
                q0 = float(q.max())
            qmax_list.append(float(q.max()))
            next_obs, reward, terminated, truncated, _ = env.step(action)
            out_learn = agent.step(obs, action, reward, next_obs, terminated)
            if out_learn is not None:
                losses.append(out_learn[0])
                q_batch.append(out_learn[1])
                y_batch.append(out_learn[2])
            obs = next_obs
            total += reward
            length += 1
        outcome = classify(env, obs, terminated, truncated)
        episode_log.append(
            {
                "episode": ep + 1,
                "return": total,
                "length": length,
                "epsilon": eps,
                "loss": float(np.mean(losses)) if losses else np.nan,
                "mean_q_max": float(np.mean(qmax_list)),
                "q_start": q0,
                "batch_q": float(np.mean(q_batch)) if q_batch else np.nan,
                "batch_target": float(np.mean(y_batch)) if y_batch else np.nan,
                "outcome": outcome,
                "landed": outcome == "aterrizaje",
                "success": total >= SUCCESS_THRESHOLD,
                "terminated": terminated,
                "truncated": truncated and not terminated,
                "total_steps": agent.total_steps,
                "updates": agent.updates,
                "wall_time": elapsed_before + time.perf_counter() - t0,
            }
        )
        done_eps = ep + 1
        if done_eps in cfg.checkpoints:
            save_checkpoint(agent, cfg, out, done_eps, seed)
            probe_log += probe(agent, cfg, done_eps, probe_env)
        if done_eps % log_every == 0:
            recent = episode_log[-log_every:]
            print(
                f"[{algo} s{seed}] ep {done_eps} ret_med={np.mean([e['return'] for e in recent]):.1f} "
                f"eps={eps:.3f} pasos={agent.total_steps} t={episode_log[-1]['wall_time']:.0f}s",
                flush=True,
            )
        if done_eps % RESUME_EVERY == 0 or done_eps == cfg.episodes:
            write_tables(out, episode_log, probe_log)
            save_state(
                {
                    "agent": agent.full_state(),
                    "episodes": episode_log,
                    "probes": probe_log,
                    "next_episode": done_eps,
                    "elapsed": elapsed_before + time.perf_counter() - t0,
                },
                state_path,
            )
    write_tables(out, episode_log, probe_log)
    done_path.write_text(str(cfg.episodes), encoding="utf-8")
    env.close()
    probe_env.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ddqn"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--root", default=str(LUNAR_RUNS))
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--overrides", default="{}")
    a = p.parse_args()
    train(a.algo, a.seed, a.episodes, Path(a.root), resume=not a.no_resume, overrides=json.loads(a.overrides))


if __name__ == "__main__":
    main()
