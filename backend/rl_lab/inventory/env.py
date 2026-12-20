from dataclasses import dataclass, asdict, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

SCENARIOS = {
    "estable": [20, 20, 20, 20, 20, 20, 20],
    "estacional": [14, 16, 18, 20, 26, 30, 16],
    "alta": [32, 32, 32, 32, 32, 32, 32],
}

SCENARIO_LABELS = {
    "estable": "Demanda estable, media 20 unidades por día",
    "estacional": "Demanda con patrón semanal, media 20 y pico el sábado",
    "alta": "Demanda alta, media 32 unidades por día",
}

OBS_MODES = {
    "full": ["inventory_fraction", "weekday_sin", "weekday_cos", "remaining_fraction"],
    "no_weekday": ["inventory_fraction", "remaining_fraction"],
}

DAY_NAMES = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


@dataclass
class InventoryParams:
    price: float = 12.0
    unit_cost: float = 6.0
    holding_cost: float = 0.2
    order_cost: float = 40.0
    stockout_penalty: float = 4.0
    capacity: int = 150
    max_order: int = 100
    order_step: int = 5
    horizon: int = 60
    initial_min: int = 20
    initial_max: int = 60
    salvage_value: float = 6.0
    scenario: str = "estable"
    lambdas: list = field(default_factory=list)
    random_start: bool = False
    obs_mode: str = "full"

    def __post_init__(self):
        if not self.lambdas:
            self.lambdas = list(SCENARIOS[self.scenario])
        if self.obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode debe ser uno de {list(OBS_MODES)}")

    def to_dict(self):
        return asdict(self)


def day_economics(inventory, order_qty, demand, p: InventoryParams, last_day=False):
    space = p.capacity - inventory
    received = int(min(order_qty, space))
    stock = inventory + received
    sold = int(min(stock, demand))
    unmet = int(demand - sold)
    end_inventory = int(stock - sold)
    revenue = p.price * sold
    purchase = p.unit_cost * received
    ordering = p.order_cost if received > 0 else 0.0
    holding = p.holding_cost * end_inventory
    penalty = p.stockout_penalty * unmet
    salvage = p.salvage_value * end_inventory if last_day else 0.0
    profit = revenue + salvage - purchase - ordering - holding - penalty
    return {
        "inventory_start": int(inventory),
        "ordered": int(order_qty),
        "received": received,
        "available": int(stock),
        "demand": int(demand),
        "sold": sold,
        "unmet": unmet,
        "inventory_end": end_inventory,
        "revenue": revenue,
        "purchase_cost": purchase,
        "order_cost": ordering,
        "holding_cost": holding,
        "penalty": penalty,
        "salvage": salvage,
        "profit": profit,
    }


class InventoryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, params: InventoryParams | None = None, scenario: str | None = None):
        super().__init__()
        if params is None:
            params = InventoryParams(scenario=scenario or "estable")
        self.p = params
        self.n_actions = params.max_order // params.order_step + 1
        self.action_space = spaces.Discrete(self.n_actions)
        if params.obs_mode == "full":
            low = np.array([0.0, -1.0, -1.0, 0.0], dtype=np.float32)
        else:
            low = np.array([0.0, 0.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=np.ones(len(low), dtype=np.float32), dtype=np.float32)
        self.inventory = 0
        self.t = 0
        self.start_weekday = 0
        self.demand = np.zeros(params.horizon, dtype=np.int64)

    def action_to_qty(self, action):
        return int(action) * self.p.order_step

    def qty_to_action(self, qty):
        a = int(round(qty / self.p.order_step))
        return int(np.clip(a, 0, self.n_actions - 1))

    def day_of_week(self, t=None):
        return (self.start_weekday + (self.t if t is None else t)) % 7

    def _obs(self):
        remaining = (self.p.horizon - self.t) / self.p.horizon
        if self.p.obs_mode == "no_weekday":
            return np.array([self.inventory / self.p.capacity, remaining], dtype=np.float32)
        d = self.day_of_week()
        ang = 2 * np.pi * d / 7
        return np.array([self.inventory / self.p.capacity, np.sin(ang), np.cos(ang), remaining], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "start_weekday" in options:
            start = options["start_weekday"]
            if not isinstance(start, (int, np.integer)) or not 0 <= start <= 6:
                raise ValueError("El día inicial debe ser un entero entre 0 y 6")
            self.start_weekday = int(start)
        elif self.p.random_start:
            self.start_weekday = int(self.np_random.integers(7))
        else:
            self.start_weekday = 0
        lam = np.array([self.p.lambdas[(self.start_weekday + t) % 7] for t in range(self.p.horizon)], dtype=np.float64)
        if "demand" in options:
            demand = np.asarray(options["demand"])
            if (demand.shape != (self.p.horizon,) or not np.issubdtype(demand.dtype, np.integer)
                    or np.any(demand < 0) or np.any(demand > np.iinfo(np.int64).max)):
                raise ValueError("La demanda debe contener un entero no negativo por día")
            self.demand = demand.astype(np.int64)
        else:
            self.demand = self.np_random.poisson(lam).astype(np.int64)
        if "initial_inventory" in options:
            initial = options["initial_inventory"]
            if not isinstance(initial, (int, np.integer)) or not 0 <= initial <= self.p.capacity:
                raise ValueError("El inventario inicial debe ser un entero entre cero y la capacidad")
            self.inventory = int(initial)
        else:
            self.inventory = int(self.np_random.integers(self.p.initial_min, self.p.initial_max + 1))
        self.t = 0
        return self._obs(), {"day": 0, "inventory": self.inventory, "start_weekday": self.start_weekday}

    def step(self, action):
        if self.t >= self.p.horizon:
            raise gym.error.ResetNeeded("Se debe reiniciar el entorno al cerrar el horizonte")
        if not self.action_space.contains(action):
            raise ValueError("La acción no pertenece al espacio de pedidos")
        qty = self.action_to_qty(action)
        last = self.t == self.p.horizon - 1
        info = day_economics(self.inventory, qty, int(self.demand[self.t]), self.p, last)
        info["day"] = self.t
        info["weekday"] = self.day_of_week()
        info["expected_demand"] = float(self.p.lambdas[self.day_of_week()])
        self.inventory = info["inventory_end"]
        self.t += 1
        return self._obs(), float(info["profit"]), last, False, info


class ScaledReward(gym.RewardWrapper):
    def __init__(self, env, scale=0.01):
        super().__init__(env)
        self.scale = scale

    def reward(self, r):
        return r * self.scale


ECON_KEYS = ("revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage", "profit",
             "demand", "sold", "unmet", "received")


class EpisodeEconomics(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._acc = {k: 0.0 for k in ECON_KEYS}
        self._acc.update({"orders": 0, "inventory_sum": 0.0, "days": 0})
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        for k in ECON_KEYS:
            self._acc[k] += info[k]
        self._acc["orders"] += int(info["received"] > 0)
        self._acc["inventory_sum"] += info["inventory_end"]
        self._acc["days"] += 1
        if term or trunc:
            e = dict(self._acc)
            e["avg_inventory"] = e.pop("inventory_sum") / max(e["days"], 1)
            e["service_level"] = e["sold"] / e["demand"] if e["demand"] else 1.0
            info = dict(info)
            info["economics"] = e
        return obs, r, term, trunc, info
