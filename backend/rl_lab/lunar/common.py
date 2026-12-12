import gymnasium as gym
import numpy as np
import torch

ENV_ID = "LunarLander-v3"
SUCCESS_THRESHOLD = 200.0
PAD_HALF_WIDTH = 0.2
TRUNCATION_MARGIN = 300


def make_env(render_mode=None):
    return gym.make(ENV_ID, render_mode=render_mode)


def classify(env, obs, terminated, truncated):
    u = env.unwrapped
    if truncated and not terminated:
        return "tiempo_agotado"
    if abs(float(obs[0])) >= 1.0:
        return "fuera_de_limites"
    if u.game_over:
        return "choque"
    if not u.lander.awake:
        return "aterrizaje"
    return "otro"


def discounted_returns(rewards, gamma):
    g = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        g[t] = acc
    return g


def greedy_episode(net, env, seed, gamma=0.99, record=False):
    obs, _ = env.reset(seed=int(seed))
    rewards, qsa, qmax = [], [], []
    frames = [] if record else None
    terminated = truncated = False
    total = 0.0
    while not (terminated or truncated):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        a = int(np.argmax(q))
        if record:
            frames.append(snapshot(env, obs, a, q))
        obs, r, terminated, truncated, _ = env.step(a)
        total += r
        rewards.append(r)
        qsa.append(float(q[a]))
        qmax.append(float(q.max()))
        if record:
            frames[-1]["reward"] = float(r)
            frames[-1]["return"] = float(total)
    outcome = classify(env, obs, terminated, truncated)
    g = discounted_returns(rewards, gamma)
    usable = len(rewards) if terminated else max(0, len(rewards) - TRUNCATION_MARGIN)
    bias = float(np.mean(np.array(qsa[:usable]) - g[:usable])) if usable > 0 else float("nan")
    result = {
        "seed": int(seed),
        "return": float(total),
        "length": len(rewards),
        "outcome": outcome,
        "landed": outcome == "aterrizaje",
        "on_pad": outcome == "aterrizaje" and abs(float(obs[0])) <= PAD_HALF_WIDTH,
        "success": total >= SUCCESS_THRESHOLD,
        "terminated": bool(terminated),
        "mean_q_taken": float(np.mean(qsa)),
        "mean_q_max": float(np.mean(qmax)),
        "q0": float(qsa[0]),
        "g0": float(g[0]),
        "mean_g": float(np.mean(g[:usable])) if usable > 0 else float("nan"),
        "q_bias": bias,
        "bias_samples": int(usable),
    }
    if record:
        result["frames"] = frames
        result["final"] = snapshot(env, obs, None, None)
    return result


def snapshot(env, obs, action, q):
    u = env.unwrapped
    lander = u.lander
    legs = u.legs
    frame = {
        "x": float(lander.position[0]),
        "y": float(lander.position[1]),
        "angle": float(lander.angle),
        "vx": float(lander.linearVelocity[0]),
        "vy": float(lander.linearVelocity[1]),
        "obs": [float(v) for v in obs],
        "legs": [[float(l.position[0]), float(l.position[1]), float(l.angle)] for l in legs],
        "contact": [bool(l.ground_contact) for l in legs],
        "action": action,
    }
    if q is not None:
        frame["q"] = [float(v) for v in q]
    return frame


def terrain(env):
    u = env.unwrapped
    from gymnasium.envs.box2d.lunar_lander import VIEWPORT_W, VIEWPORT_H, SCALE
    polys = [[[float(p[0]), float(p[1])] for p in poly] for poly in u.sky_polys]
    top = []
    for poly in polys:
        top.append(poly[0])
    top.append(polys[-1][1])
    return {
        "width": VIEWPORT_W / SCALE,
        "height": VIEWPORT_H / SCALE,
        "helipad_x1": float(u.helipad_x1),
        "helipad_x2": float(u.helipad_x2),
        "helipad_y": float(u.helipad_y),
        "surface": top,
    }
