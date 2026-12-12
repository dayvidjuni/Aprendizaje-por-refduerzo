import numpy as np

from rl_lab.inventory.env import InventoryEnv, InventoryParams

TUNING_SEEDS = list(range(10_000, 10_100))
EVAL_SEEDS = list(range(900_000, 900_200))
PPO_TRAIN_SEEDS = [0, 1, 2]


class SSPolicy:
    name = "sS"

    def __init__(self, s, S):
        self.s = int(s)
        self.S = int(S)

    def __call__(self, env: InventoryEnv, obs):
        if env.inventory <= self.s:
            return env.qty_to_action(self.S - env.inventory)
        return 0

    def describe(self):
        return {"s": self.s, "S": self.S}


class PPOPolicy:
    name = "PPO"

    def __init__(self, model):
        self.model = model
        self.observation_size = model.observation_space.shape[0]

    def __call__(self, env, obs):
        # Published models predate the remaining-time feature.
        if self.observation_size == 3:
            obs = obs[:3]
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)


class RandomPolicy:
    name = "aleatoria"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, obs):
        return int(self.rng.integers(env.n_actions))


def run_episode(policy, env: InventoryEnv, seed, record=False):
    obs, _ = env.reset(seed=int(seed))
    totals = {
        "revenue": 0.0, "purchase_cost": 0.0, "order_cost": 0.0, "holding_cost": 0.0,
        "penalty": 0.0, "salvage": 0.0, "profit": 0.0, "demand": 0, "sold": 0, "unmet": 0,
        "orders": 0, "received": 0,
    }
    inv_sum = 0.0
    days = []
    done = False
    while not done:
        a = policy(env, obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        for k in ("revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage", "profit"):
            totals[k] += info[k]
        totals["demand"] += info["demand"]
        totals["sold"] += info["sold"]
        totals["unmet"] += info["unmet"]
        totals["received"] += info["received"]
        totals["orders"] += int(info["received"] > 0)
        inv_sum += info["inventory_end"]
        if record:
            days.append(info)
    h = env.p.horizon
    totals["avg_inventory"] = inv_sum / h
    totals["service_level"] = totals["sold"] / totals["demand"] if totals["demand"] else 1.0
    totals["avg_daily_profit"] = totals["profit"] / h
    totals["seed"] = int(seed)
    if record:
        totals["days"] = days
    return totals


def tune_ss(params: InventoryParams, seeds=TUNING_SEEDS, s_grid=None, S_grid=None):
    env = InventoryEnv(InventoryParams(**params.to_dict()))
    step = params.order_step
    s_grid = s_grid or list(range(0, params.capacity + 1, step))
    S_grid = S_grid or list(range(step, params.capacity + 1, step))
    demands = []
    inits = []
    for sd in seeds:
        env.reset(seed=sd)
        demands.append(env.demand.copy())
        inits.append(env.inventory)
    results = []
    for s in s_grid:
        for S in S_grid:
            if S <= s:
                continue
            pol = SSPolicy(s, S)
            profits = []
            for dmd, inv0 in zip(demands, inits):
                obs, _ = env.reset(options={"demand": dmd, "initial_inventory": inv0})
                total = 0.0
                done = False
                while not done:
                    obs, r, term, trunc, _ = env.step(pol(env, obs))
                    total += r
                    done = term or trunc
                profits.append(total)
            results.append({"s": s, "S": S, "mean_profit": float(np.mean(profits)), "std_profit": float(np.std(profits))})
    best = max(results, key=lambda d: d["mean_profit"])
    return best, results
