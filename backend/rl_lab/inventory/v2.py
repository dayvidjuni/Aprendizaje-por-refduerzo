from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from scipy import stats

from rl_lab.inventory.env import InventoryEnv, InventoryParams

SEED_PARTITIONS = {
    "ppo_train_env": {"start": 1_000_000, "stop": 4_000_000, "rule": "1_000_000 + semilla_modelo * 1000 + indice_entorno"},
    "calibracion_reglas": {"start": 5_000_000, "stop": 5_000_500},
    "validacion": {"start": 6_000_000, "stop": 6_000_500},
    "prueba": {"start": 7_000_000, "stop": 7_001_000},
}
CALIBRATION_SEEDS = list(range(5_000_000, 5_000_500))
VALIDATION_SEEDS = list(range(6_000_000, 6_000_500))
TEST_SEEDS = list(range(7_000_000, 7_001_000))
TRACE_SEEDS = TEST_SEEDS[:3]


def ppo_env_seed_base(model_seed):
    return 1_000_000 + int(model_seed) * 1000


@dataclass
class Sequences:
    demand: np.ndarray
    init: np.ndarray
    start: np.ndarray
    seeds: np.ndarray

    def __len__(self):
        return len(self.seeds)


def sample_sequences(params: InventoryParams, seeds, n_products=1, lambdas_list=None):
    if n_products == 1:
        env = InventoryEnv(InventoryParams(**params.to_dict()))
        dem, ini, st = [], [], []
        for s in seeds:
            env.reset(seed=int(s))
            dem.append(env.demand.copy())
            ini.append(env.inventory)
            st.append(env.start_weekday)
        return Sequences(np.array(dem, dtype=np.int64), np.array(ini, dtype=np.int64), np.array(st, dtype=np.int64),
                         np.array(seeds, dtype=np.int64))
    raise ValueError("usar MultiProductEnv.sample_sequences")


class BatchSim:
    def __init__(self, params: InventoryParams, seqs: Sequences, lead_time=0):
        self.p = params
        self.L = int(lead_time)
        self.seqs = seqs
        self.N = len(seqs)
        self.inv = seqs.init.astype(np.int64).copy()
        self.npipe = max(self.L - 1, 0)
        self.pipe = np.zeros((self.N, self.npipe), dtype=np.int64)
        self.t = 0
        self.lam_table = np.array([[params.lambdas[(s + t) % 7] for t in range(params.horizon)] for s in range(7)], dtype=np.float64)

    @property
    def weekday(self):
        return (self.seqs.start + self.t) % 7

    @property
    def position(self):
        return self.inv + self.pipe.sum(axis=1)

    @property
    def remaining(self):
        return (self.p.horizon - self.t) / self.p.horizon

    def obs(self, obs_mode="full"):
        cols = [self.inv / self.p.capacity]
        for j in range(self.npipe):
            cols.append(self.pipe[:, j] / self.p.capacity)
        if obs_mode == "full":
            ang = 2 * np.pi * self.weekday / 7
            cols += [np.sin(ang), np.cos(ang)]
        cols.append(np.full(self.N, self.remaining))
        return np.stack(cols, axis=1).astype(np.float32)

    def step(self, qty):
        p = self.p
        qty = np.asarray(qty, dtype=np.int64)
        space = p.capacity - self.position
        accepted = np.minimum(qty, space)
        demand = self.seqs.demand[:, self.t]
        last = self.t == p.horizon - 1
        if self.L == 0:
            stock = self.inv + accepted
        else:
            stock = self.inv
        sold = np.minimum(stock, demand)
        unmet = demand - sold
        end = stock - sold
        revenue = p.price * sold
        purchase = p.unit_cost * accepted
        ordering = np.where(accepted > 0, p.order_cost, 0.0)
        holding = p.holding_cost * end
        penalty = p.stockout_penalty * unmet
        if self.L > 0:
            pipe = np.concatenate([self.pipe, accepted[:, None]], axis=1)
            arriving = pipe[:, 0]
            self.pipe = pipe[:, 1:]
            pending_value = self.pipe.sum(axis=1) + arriving
        else:
            arriving = np.zeros(self.N, dtype=np.int64)
            pending_value = np.zeros(self.N, dtype=np.int64)
        salvage = p.salvage_value * (end + pending_value) if last else np.zeros(self.N)
        profit = revenue + salvage - purchase - ordering - holding - penalty
        info = {
            "day": self.t, "inventory_start": self.inv.copy(), "ordered": qty, "received": accepted, "available": stock,
            "demand": demand, "sold": sold, "unmet": unmet, "inventory_end": end, "revenue": revenue,
            "purchase_cost": purchase, "order_cost": ordering, "holding_cost": holding, "penalty": penalty,
            "salvage": salvage, "profit": profit, "pipeline_after": self.pipe.sum(axis=1).copy() if self.L else np.zeros(self.N, dtype=np.int64),
        }
        self.inv = end + arriving
        self.t += 1
        return info


SUM_KEYS = ["revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage", "profit", "demand", "sold", "unmet", "received"]


def evaluate(policy, params, seqs, lead_time=0, record=False):
    sim = BatchSim(params, seqs, lead_time)
    if hasattr(policy, "begin"):
        policy.begin(sim)
    tot = {k: np.zeros(sim.N) for k in SUM_KEYS}
    orders = np.zeros(sim.N)
    inv_sum = np.zeros(sim.N)
    days = []
    for t in range(params.horizon):
        qty = policy.act(sim)
        info = sim.step(qty)
        for k in SUM_KEYS:
            tot[k] += info[k]
        orders += info["received"] > 0
        inv_sum += info["inventory_end"]
        if record:
            days.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in info.items()})
    df = pd.DataFrame(tot)
    df["orders"] = orders
    df["avg_inventory"] = inv_sum / params.horizon
    df["service_level"] = np.where(df["demand"] > 0, df["sold"] / df["demand"].clip(lower=1), 1.0)
    df["seed"] = seqs.seeds
    df["start_weekday"] = seqs.start
    df["initial_inventory"] = seqs.init
    if record:
        return df, days
    return df


def round_qty(x, p):
    a = np.clip(np.round(np.asarray(x, dtype=np.float64) / p.order_step), 0, p.max_order // p.order_step)
    return (a * p.order_step).astype(np.int64)


class RandomRule:
    name = "aleatoria"

    def __init__(self, seed=7):
        self.seed = seed

    def begin(self, sim):
        self.rng = np.random.default_rng(self.seed)

    def act(self, sim):
        n = sim.p.max_order // sim.p.order_step + 1
        return self.rng.integers(n, size=sim.N) * sim.p.order_step

    def describe(self):
        return {"seed": self.seed}


class FixedSS:
    name = "sS_fija"

    def __init__(self, s, S):
        self.s, self.S = int(s), int(S)

    def act(self, sim):
        pos = sim.position
        return np.where(pos <= self.s, round_qty(self.S - pos, sim.p), 0)

    def describe(self):
        return {"s": self.s, "S": self.S}


class WeeklySS:
    name = "sS_semanal"

    def __init__(self, s_w, S_w):
        self.s_w = np.array(s_w, dtype=np.int64)
        self.S_w = np.array(S_w, dtype=np.int64)

    def targets(self, sim):
        w = sim.weekday
        return self.s_w[w], self.S_w[w]

    def act(self, sim):
        pos = sim.position
        s, S = self.targets(sim)
        return np.where(pos <= s, round_qty(S - pos, sim.p), 0)

    def describe(self):
        return {"s_w": self.s_w.tolist(), "S_w": self.S_w.tolist()}


class HorizonSS(WeeklySS):
    name = "sS_horizonte"

    def __init__(self, s_w, S_w, alpha):
        super().__init__(s_w, S_w)
        self.alpha = float(alpha)

    def begin(self, sim):
        cum = np.cumsum(sim.lam_table[:, ::-1], axis=1)[:, ::-1]
        self.cap_table = stats.poisson.ppf(self.alpha, cum).astype(np.int64)
        self.cap_table = np.concatenate([self.cap_table, np.zeros((7, 1), dtype=np.int64)], axis=1)
        self.lt = sim.L

    def act(self, sim):
        pos = sim.position
        s, S = self.targets(sim)
        cap = self.cap_table[sim.seqs.start, sim.t]
        target = np.minimum(S, cap)
        return np.where((pos <= s) & (target > pos), round_qty(target - pos, sim.p), 0)

    def describe(self):
        d = super().describe()
        d["alpha"] = self.alpha
        return d


class DPPolicy:
    name = "PD_optima"

    def __init__(self, tables):
        self.tables = tables

    def act(self, sim):
        a = np.zeros(sim.N, dtype=np.int64)
        for s in np.unique(sim.seqs.start):
            m = sim.seqs.start == s
            a[m] = self.tables[int(s)][sim.t, sim.inv[m]]
        return a * sim.p.order_step


class PPOBatch:
    name = "PPO"

    def __init__(self, model, obs_mode="full", lead_time=0):
        self.model = model
        self.obs_mode = obs_mode

    def act(self, sim):
        a, _ = self.model.predict(sim.obs(self.obs_mode), deterministic=True)
        return np.asarray(a, dtype=np.int64) * sim.p.order_step


def mean_profit(policy, params, seqs, lead_time=0):
    return float(evaluate(policy, params, seqs, lead_time)["profit"].mean())


def calibrate_fixed(params, seqs, lead_time=0):
    step = params.order_step
    rows = []
    for s in range(0, params.capacity + 1, step):
        for S in range(s + step, params.capacity + 1, step):
            rows.append({"s": s, "S": S, "mean_profit": mean_profit(FixedSS(s, S), params, seqs, lead_time)})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["mean_profit"].idxmax()]
    return FixedSS(int(best.s), int(best.S)), grid


def calibrate_weekly(params, seqs, init: FixedSS, lead_time=0, sweeps=4):
    step = params.order_step
    s_w = [init.s] * 7
    S_w = [init.S] * 7
    best = mean_profit(WeeklySS(s_w, S_w), params, seqs, lead_time)
    history = [{"sweep": 0, "mean_profit": best}]
    for sw in range(1, sweeps + 1):
        improved = False
        for d in range(7):
            for which in ("s", "S"):
                cand_vals = range(0, params.capacity + 1, step)
                for v in cand_vals:
                    s2, S2 = list(s_w), list(S_w)
                    if which == "s":
                        if v >= S2[d]:
                            continue
                        s2[d] = v
                    else:
                        if v <= s2[d]:
                            continue
                        S2[d] = v
                    m = mean_profit(WeeklySS(s2, S2), params, seqs, lead_time)
                    if m > best + 1e-9:
                        best, s_w, S_w, improved = m, s2, S2, True
        history.append({"sweep": sw, "mean_profit": best})
        if not improved:
            break
    return WeeklySS(s_w, S_w), pd.DataFrame(history)


def calibrate_horizon(params, seqs, weekly: WeeklySS, lead_time=0):
    rows = []
    for alpha in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99, 0.999]:
        rows.append({"alpha": alpha, "mean_profit": mean_profit(HorizonSS(weekly.s_w, weekly.S_w, alpha), params, seqs, lead_time)})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["mean_profit"].idxmax()]
    return HorizonSS(weekly.s_w, weekly.S_w, float(best.alpha)), grid


class LeadTimeInventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, params: InventoryParams | None = None, lead_time=1):
        super().__init__()
        self.p = params or InventoryParams(scenario="estacional")
        self.L = int(lead_time)
        self.n_actions = self.p.max_order // self.p.order_step + 1
        self.action_space = spaces.Discrete(self.n_actions)
        npipe = max(self.L - 1, 0)
        n = 1 + npipe + (2 if self.p.obs_mode == "full" else 0) + 1
        low = np.zeros(n, dtype=np.float32)
        if self.p.obs_mode == "full":
            low[1 + npipe:3 + npipe] = -1.0
        self.observation_space = spaces.Box(low=low, high=np.ones(n, dtype=np.float32), dtype=np.float32)
        self.base = InventoryEnv(InventoryParams(**{**self.p.to_dict(), "obs_mode": "full"}))
        self.sim = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.base.reset(seed=seed)
        seqs = Sequences(self.base.demand[None, :].copy(), np.array([self.base.inventory]), np.array([self.base.start_weekday]), np.array([0]))
        self.sim = BatchSim(self.p, seqs, self.L)
        return self.sim.obs(self.p.obs_mode)[0], {"day": 0, "inventory": int(self.sim.inv[0])}

    def step(self, action):
        if self.sim is None or self.sim.t >= self.p.horizon:
            raise gym.error.ResetNeeded("Se debe reiniciar el entorno")
        if not self.action_space.contains(action):
            raise ValueError("La acción no pertenece al espacio de pedidos")
        info_b = self.sim.step(np.array([int(action) * self.p.order_step]))
        info = {k: (v[0].item() if isinstance(v, np.ndarray) else v) for k, v in info_b.items()}
        last = self.sim.t == self.p.horizon
        return self.sim.obs(self.p.obs_mode)[0], float(info["profit"]), last, False, info


MULTI_PRODUCTS = {
    "A": {"lambdas": [20, 20, 20, 20, 20, 20, 20], "price": 12.0, "unit_cost": 6.0, "holding_cost": 0.2,
          "stockout_penalty": 4.0, "salvage_value": 6.0, "order_cost": 40.0},
    "B": {"lambdas": [7, 8, 9, 10, 13, 15, 8], "price": 20.0, "unit_cost": 11.0, "holding_cost": 0.35,
          "stockout_penalty": 6.0, "salvage_value": 11.0, "order_cost": 40.0},
}
MULTI_CAPACITY = 180
MULTI_INIT = {"A": (20, 60), "B": (10, 30)}


@dataclass
class MultiSequences:
    demand: np.ndarray
    init: np.ndarray
    seeds: np.ndarray

    def __len__(self):
        return len(self.seeds)


def sample_multi_sequences(seeds, horizon=60):
    dem, ini = [], []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        d = []
        for k in ("A", "B"):
            lam = np.array([MULTI_PRODUCTS[k]["lambdas"][t % 7] for t in range(horizon)], dtype=np.float64)
            d.append(rng.poisson(lam))
        dem.append(np.stack(d))
        ini.append([rng.integers(MULTI_INIT[k][0], MULTI_INIT[k][1] + 1) for k in ("A", "B")])
    return MultiSequences(np.array(dem, dtype=np.int64), np.array(ini, dtype=np.int64), np.array(seeds, dtype=np.int64))


class MultiSim:
    horizon = 60
    capacity = MULTI_CAPACITY
    order_step = 5
    max_order = 100

    def __init__(self, seqs: MultiSequences):
        self.seqs = seqs
        self.N = len(seqs)
        self.inv = seqs.init.copy()
        self.t = 0
        self.prod = [MULTI_PRODUCTS["A"], MULTI_PRODUCTS["B"]]
        self.L = 0

    @property
    def weekday(self):
        return np.full(self.N, self.t % 7)

    @property
    def remaining(self):
        return (self.horizon - self.t) / self.horizon

    def obs(self, obs_mode="full"):
        ang = 2 * np.pi * (self.t % 7) / 7
        cols = [self.inv[:, 0] / self.capacity, self.inv[:, 1] / self.capacity,
                np.full(self.N, np.sin(ang)), np.full(self.N, np.cos(ang)), np.full(self.N, self.remaining)]
        return np.stack(cols, axis=1).astype(np.float32)

    def step(self, qty):
        qty = np.asarray(qty, dtype=np.int64).reshape(self.N, 2)
        space = self.capacity - self.inv.sum(axis=1)
        total = qty.sum(axis=1)
        over = total > space
        acc = qty.copy()
        if over.any():
            f = np.where(total > 0, space / np.maximum(total, 1), 0.0)
            scaled = np.floor(qty * f[:, None] / self.order_step) * self.order_step
            acc[over] = scaled[over].astype(np.int64)
        stock = self.inv + acc
        demand = self.seqs.demand[:, :, self.t]
        sold = np.minimum(stock, demand)
        unmet = demand - sold
        end = stock - sold
        last = self.t == self.horizon - 1
        out = {k: np.zeros((self.N, 2)) for k in ("revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage")}
        for j, pr in enumerate(self.prod):
            out["revenue"][:, j] = pr["price"] * sold[:, j]
            out["purchase_cost"][:, j] = pr["unit_cost"] * acc[:, j]
            out["order_cost"][:, j] = np.where(acc[:, j] > 0, pr["order_cost"], 0.0)
            out["holding_cost"][:, j] = pr["holding_cost"] * end[:, j]
            out["penalty"][:, j] = pr["stockout_penalty"] * unmet[:, j]
            out["salvage"][:, j] = pr["salvage_value"] * end[:, j] if last else 0.0
        profit = out["revenue"] + out["salvage"] - out["purchase_cost"] - out["order_cost"] - out["holding_cost"] - out["penalty"]
        info = {k: v for k, v in out.items()}
        info.update({"profit": profit, "demand": demand, "sold": sold, "unmet": unmet, "received": acc, "inventory_end": end,
                     "ordered": qty, "day": self.t})
        self.inv = end
        self.t += 1
        return info


def evaluate_multi(policy, seqs: MultiSequences, record=False):
    sim = MultiSim(seqs)
    if hasattr(policy, "begin"):
        policy.begin(sim)
    keys = ["revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage", "profit", "demand", "sold", "unmet", "received"]
    tot = {k: np.zeros((sim.N, 2)) for k in keys}
    orders = np.zeros((sim.N, 2))
    inv_sum = np.zeros((sim.N, 2))
    days = []
    for t in range(sim.horizon):
        info = sim.step(policy.act(sim))
        for k in keys:
            tot[k] += info[k]
        orders += info["received"] > 0
        inv_sum += info["inventory_end"]
        if record:
            days.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in info.items()})
    df = pd.DataFrame({"seed": seqs.seeds})
    for k in keys:
        df[k] = tot[k].sum(axis=1)
        df[f"{k}_A"] = tot[k][:, 0]
        df[f"{k}_B"] = tot[k][:, 1]
    df["orders"] = orders.sum(axis=1)
    df["avg_inventory"] = inv_sum.sum(axis=1) / sim.horizon
    df["avg_inventory_A"] = inv_sum[:, 0] / sim.horizon
    df["avg_inventory_B"] = inv_sum[:, 1] / sim.horizon
    df["service_level"] = df["sold"] / df["demand"].clip(lower=1)
    df["service_level_A"] = df["sold_A"] / df["demand_A"].clip(lower=1)
    df["service_level_B"] = df["sold_B"] / df["demand_B"].clip(lower=1)
    if record:
        return df, days
    return df


class MultiSS:
    name = "sS_fija"

    def __init__(self, s, S):
        self.s = np.array(s, dtype=np.int64).reshape(-1, 2) if np.ndim(s) == 2 else np.tile(np.array(s, dtype=np.int64), (7, 1))
        self.S = np.array(S, dtype=np.int64).reshape(-1, 2) if np.ndim(S) == 2 else np.tile(np.array(S, dtype=np.int64), (7, 1))

    def act(self, sim):
        w = sim.t % 7
        s, S = self.s[w], self.S[w]
        q = np.clip(np.round((S[None, :] - sim.inv) / sim.order_step), 0, sim.max_order // sim.order_step) * sim.order_step
        return np.where(sim.inv <= s[None, :], q, 0).astype(np.int64)

    def describe(self):
        return {"s": self.s.tolist(), "S": self.S.tolist()}


class MultiRandom(RandomRule):
    def act(self, sim):
        return self.rng.integers(sim.max_order // sim.order_step + 1, size=(sim.N, 2)) * sim.order_step


class MultiPPO:
    name = "PPO"

    def __init__(self, model):
        self.model = model

    def act(self, sim):
        a, _ = self.model.predict(sim.obs(), deterministic=True)
        return np.asarray(a, dtype=np.int64) * sim.order_step


def calibrate_multi(seqs, weekly=False, sweeps=4):
    def mp(s, S):
        return float(evaluate_multi(MultiSS(s, S), seqs)["profit"].mean())
    s = np.array([20, 10])
    S = np.array([90, 50])
    best_val = mp(s, S)
    hist = []
    for sw in range(sweeps):
        improved = False
        for j in range(2):
            for which in ("s", "S"):
                for v in range(0, MULTI_CAPACITY + 1, 5):
                    s2, S2 = s.copy(), S.copy()
                    if which == "s":
                        if v >= S2[j]:
                            continue
                        s2[j] = v
                    else:
                        if v <= s2[j]:
                            continue
                        S2[j] = v
                    m = mp(s2, S2)
                    if m > best_val + 1e-9:
                        best_val, s, S, improved = m, s2, S2, True
        hist.append({"sweep": sw + 1, "mean_profit": best_val})
        if not improved:
            break
    fixed = MultiSS(s, S)
    if not weekly:
        return fixed, pd.DataFrame(hist)
    sw_, Sw_ = np.tile(s, (7, 1)), np.tile(S, (7, 1))
    for sw in range(sweeps):
        improved = False
        for d in range(7):
            for j in range(2):
                for which in ("s", "S"):
                    for v in range(0, MULTI_CAPACITY + 1, 5):
                        a, b = sw_.copy(), Sw_.copy()
                        if which == "s":
                            if v >= b[d, j]:
                                continue
                            a[d, j] = v
                        else:
                            if v <= a[d, j]:
                                continue
                            b[d, j] = v
                        m = mp(a, b)
                        if m > best_val + 1e-9:
                            best_val, sw_, Sw_, improved = m, a, b, True
        hist.append({"sweep": 100 + sw + 1, "mean_profit": best_val})
        if not improved:
            break
    return MultiSS(sw_, Sw_), pd.DataFrame(hist)


class MultiProductEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        n = MultiSim.max_order // MultiSim.order_step + 1
        self.action_space = spaces.MultiDiscrete([n, n])
        low = np.array([0, 0, -1, -1, 0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=np.ones(5, dtype=np.float32), dtype=np.float32)
        self.sim = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = int(self.np_random.integers(2**31 - 1))
        self.sim = MultiSim(sample_multi_sequences([s]))
        return self.sim.obs()[0], {}

    def step(self, action):
        if self.sim is None or self.sim.t >= self.sim.horizon:
            raise gym.error.ResetNeeded("Se debe reiniciar el entorno")
        q = np.asarray(action, dtype=np.int64).reshape(1, 2) * MultiSim.order_step
        info_b = self.sim.step(q)
        info = {}
        for k, v in info_b.items():
            if isinstance(v, np.ndarray):
                info[k] = float(v[0].sum())
            else:
                info[k] = v
        info["inventory_end"] = float(info_b["inventory_end"][0].sum())
        last = self.sim.t == self.sim.horizon
        return self.sim.obs()[0], float(info["profit"]), last, False, info
