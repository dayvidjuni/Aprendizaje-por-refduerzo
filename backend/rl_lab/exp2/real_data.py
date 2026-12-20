import argparse
import hashlib
import json
import zipfile

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from rl_lab.exp2.common import EXP2, atomic_write_json
from rl_lab.inventory import dp
from rl_lab.inventory.env import InventoryParams
from rl_lab.inventory.v2 import BatchSim, DPPolicy, RandomRule, Sequences, calibrate_fixed, calibrate_weekly, evaluate

DIR = EXP2 / "datos_reales"
RAW = DIR / "descarga" / "online_retail.zip"
CACHE = DIR / "ventas_limpias.csv.gz"
SERIES = DIR / "series_diarias.csv"
META = DIR / "metadatos.json"
SOURCE = {
    "nombre": "Online Retail", "repositorio": "UCI Machine Learning Repository",
    "url": "https://archive.ics.uci.edu/dataset/352/online+retail",
    "descarga": "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
    "doi": "https://doi.org/10.24432/C5BW33", "licencia": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "cita": "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33",
}
NON_PRODUCT = {"POST", "D", "M", "BANK CHARGES", "AMAZONFEE", "DOT", "CRUK", "S", "PADS", "B", "C2", "m"}
HORIZON = 60
N_PRODUCTS = 5
TARGET_MEAN_LOTS = 20
TRADING_WEEKDAYS = [0, 1, 2, 3, 4, 6]
CAL_SEEDS = list(range(8_000_000, 8_000_500))
PPO_SEED_BASE = 9_000_000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_clean():
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["InvoiceDate"], dtype={"StockCode": str, "InvoiceNo": str})
    with zipfile.ZipFile(RAW) as z:
        with z.open("Online Retail.xlsx") as f:
            df = pd.read_excel(f, dtype={"InvoiceNo": str, "StockCode": str})
    steps = {"filas_originales": int(len(df))}
    df = df.dropna(subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"])
    steps["tras_quitar_nulos"] = int(len(df))
    df = df[~df["InvoiceNo"].str.upper().str.startswith("C")]
    steps["tras_quitar_cancelaciones"] = int(len(df))
    df = df[df["Quantity"] > 0]
    steps["tras_quitar_cantidades_no_positivas"] = int(len(df))
    df = df[df["UnitPrice"] > 0]
    steps["tras_quitar_precios_no_positivos"] = int(len(df))
    df = df[~df["StockCode"].str.strip().isin(NON_PRODUCT)]
    steps["tras_quitar_codigos_no_producto"] = int(len(df))
    df = df[["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "Country"]]
    df.to_csv(CACHE, index=False)
    atomic_write_json(DIR / "limpieza.json", steps)
    return df


def build():
    df = load_clean()
    df["date"] = df["InvoiceDate"].dt.normalize()
    days = np.array(sorted(df["date"].unique()))
    n = len(days)
    test_days = days[n - HORIZON:]
    val_days = days[n - 2 * HORIZON:n - HORIZON]
    train_days = days[: n - 2 * HORIZON]
    daily = df.groupby(["StockCode", "date"])["Quantity"].sum().unstack(fill_value=0).reindex(columns=days, fill_value=0)
    tr = daily[train_days]
    coverage = (tr > 0).mean(axis=1)
    cand = tr[coverage >= 0.7].sum(axis=1).sort_values(ascending=False)
    chosen = list(cand.index[:N_PRODUCTS])
    desc = df.groupby("StockCode")["Description"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else "")
    price = df[df["date"].isin(train_days)].groupby("StockCode")["UnitPrice"].median()
    products = {}
    rows = []
    for code in chosen:
        mean_train = float(tr.loc[code].mean())
        lot = max(1, int(round(mean_train / TARGET_MEAN_LOTS)))
        lots = np.round(daily.loc[code].values / lot).astype(np.int64)
        products[code] = {"descripcion": str(desc.get(code, "")), "unidades_por_lote": lot, "media_entrenamiento_unidades": mean_train,
                          "cobertura_entrenamiento": float(coverage[code]), "precio_mediano_entrenamiento": float(price.get(code, np.nan)),
                          "media_lotes_entrenamiento": float(lots[: len(train_days)].mean()),
                          "cv_lotes_entrenamiento": float(lots[: len(train_days)].std() / max(lots[: len(train_days)].mean(), 1e-9)),
                          "max_lotes_entrenamiento": int(lots[: len(train_days)].max())}
        for d, q, l in zip(days, daily.loc[code].values, lots):
            split = "entrenamiento" if d in set(train_days) else ("validacion" if d in set(val_days) else "prueba")
            rows.append({"stock_code": code, "date": pd.Timestamp(d).date().isoformat(), "weekday": pd.Timestamp(d).weekday(),
                         "units": int(q), "lots": int(l), "split": split})
    pd.DataFrame(rows).to_csv(SERIES, index=False)
    meta = {"fuente": SOURCE, "sha256_zip": sha256(RAW), "dias_con_ventas": int(n),
            "periodo": [pd.Timestamp(days[0]).date().isoformat(), pd.Timestamp(days[-1]).date().isoformat()],
            "particion": {"entrenamiento": [pd.Timestamp(train_days[0]).date().isoformat(), pd.Timestamp(train_days[-1]).date().isoformat(), len(train_days)],
                          "validacion": [pd.Timestamp(val_days[0]).date().isoformat(), pd.Timestamp(val_days[-1]).date().isoformat(), len(val_days)],
                          "prueba": [pd.Timestamp(test_days[0]).date().isoformat(), pd.Timestamp(test_days[-1]).date().isoformat(), len(test_days)]},
            "criterio_productos": "cobertura >= 70 % de dias de entrenamiento con ventas, mayor volumen de entrenamiento; solo datos de entrenamiento",
            "productos": products,
            "supuestos": ["Las ventas registradas se usan como demanda observada; no incluyen ventas perdidas por falta de stock, por lo que subestiman la demanda real.",
                          "Los dias sin registro en toda la tienda (sabados y feriados) no son epocas de decision.",
                          "La demanda se expresa en lotes de tamano fijo por producto para que la media de entrenamiento sea cercana a 20 lotes por dia.",
                          "Los parametros economicos por lote son los del entorno sintetico (precio 12, costo 6, almacenamiento 0,2, pedido 40, faltante 4, residual 6).",
                          "Evaluacion retrospectiva; no es una implementacion empresarial."]}
    atomic_write_json(META, meta)
    return meta


def series():
    return pd.read_csv(SERIES, dtype={"stock_code": str})


def product_data(code):
    s = series()
    s = s[s.stock_code == code]
    tr = s[s.split == "entrenamiento"]
    by_wd = {w: tr[tr.weekday == w]["lots"].values for w in TRADING_WEEKDAYS}
    return s, by_wd


class RealSim(BatchSim):
    @property
    def weekday(self):
        return self.seqs.weekdays[:, min(self.t, self.seqs.weekdays.shape[1] - 1)]


class RealSeqs(Sequences):
    pass


def bootstrap_sequences(by_wd, seeds):
    dem, ini, st, wds = [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        off = int(rng.integers(len(TRADING_WEEKDAYS)))
        cal = [TRADING_WEEKDAYS[(off + t) % len(TRADING_WEEKDAYS)] for t in range(HORIZON)]
        d = [int(rng.choice(by_wd[w])) for w in cal]
        dem.append(d)
        ini.append(int(rng.integers(20, 61)))
        st.append(off)
        wds.append(cal)
    q = RealSeqs(np.array(dem, dtype=np.int64), np.array(ini, dtype=np.int64), np.array(st, dtype=np.int64), np.array(seeds, dtype=np.int64))
    q.weekdays = np.array(wds, dtype=np.int64)
    return q


def actual_sequences(s, split, inits=(20, 30, 40, 50, 60)):
    part = s[s.split == split].sort_values("date").iloc[:HORIZON]
    d = part["lots"].values.astype(np.int64)
    w = part["weekday"].values.astype(np.int64)
    q = RealSeqs(np.tile(d, (len(inits), 1)), np.array(inits, dtype=np.int64), np.zeros(len(inits), dtype=np.int64),
                 np.array(inits, dtype=np.int64))
    q.weekdays = np.tile(w, (len(inits), 1))
    return q


def run(pol, params, seqs):
    sim_cls = RealSim
    from rl_lab.inventory import v2
    orig = v2.BatchSim
    v2.BatchSim = sim_cls
    try:
        return evaluate(pol, params, seqs)
    finally:
        v2.BatchSim = orig


def empirical_pmf(values, cap):
    counts = np.bincount(np.asarray(values, dtype=np.int64))
    return counts / counts.sum()


def dp_policy(by_wd, params, calendars):
    tables = {}
    for key, cal in calendars.items():
        pmfs = [empirical_pmf(by_wd[w], params.capacity) for w in cal]
        tables[key] = dp.solve(params, pmf_seq=pmfs)["policy"]
    return DPPolicy(tables)


class EmpiricalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, code):
        super().__init__()
        self.code = code
        _, self.by_wd = product_data(code)
        self.p = InventoryParams(scenario="estable")
        self.p.horizon = HORIZON
        self.action_space = spaces.Discrete(self.p.max_order // self.p.order_step + 1)
        self.observation_space = spaces.Box(low=np.array([0, -1, -1, 0], dtype=np.float32), high=np.ones(4, dtype=np.float32), dtype=np.float32)
        self.sim = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        s = int(self.np_random.integers(2**31 - 1))
        self.sim = RealSim(self.p, bootstrap_sequences(self.by_wd, [s]))
        return self.sim.obs("full")[0], {}

    def step(self, action):
        info_b = self.sim.step(np.array([int(action) * self.p.order_step]))
        info = {k: (v[0].item() if isinstance(v, np.ndarray) else v) for k, v in info_b.items()}
        return self.sim.obs("full")[0], float(info["profit"]), self.sim.t == HORIZON, False, info


def sensitivity_sets():
    base = {"holding_cost": 0.2, "stockout_penalty": 4.0, "order_cost": 40.0}
    sets = {"base": {}}
    for k, v in base.items():
        sets[f"{k}_x0.5"] = {k: v * 0.5}
        sets[f"{k}_x2"] = {k: v * 2}
    return sets


def evaluate_products(ppo_models=None):
    meta = json.loads(META.read_text(encoding="utf-8"))
    rows = []
    rules_out = {}
    for code in meta["productos"]:
        s, by_wd = product_data(code)
        cal = bootstrap_sequences(by_wd, CAL_SEEDS)
        tst = actual_sequences(s, "prueba")
        for sname, change in sensitivity_sets().items():
            p = InventoryParams(scenario="estable", **change)
            p.horizon = HORIZON
            from rl_lab.inventory import v2
            orig = v2.BatchSim
            v2.BatchSim = RealSim
            try:
                fixed, _ = calibrate_fixed(p, cal)
                weekly, _ = calibrate_weekly(p, cal, fixed)
            finally:
                v2.BatchSim = orig
            calendars = {0: list(tst.weekdays[0])}
            pols = {"aleatoria": RandomRule(7), "sS_fija": fixed, "sS_semanal": weekly,
                    "PD_modelo_empirico": dp_policy(by_wd, p, calendars)}
            for name, (path, step) in (ppo_models or {}).get(code, {}).items():
                from stable_baselines3 import PPO
                from rl_lab.inventory.v2 import PPOBatch
                pols[name] = PPOBatch(PPO.load(path, device="cpu"))
            for name, pol in pols.items():
                df = run(pol, p, tst)
                df.insert(0, "policy", name)
                df["stock_code"] = code
                df["costos"] = sname
                df["particion"] = "prueba"
                rows.append(df)
            rules_out[f"{code}|{sname}"] = {"sS_fija": fixed.describe(), "sS_semanal": weekly.describe()}
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(DIR / "evaluacion_prueba.csv", index=False)
    atomic_write_json(DIR / "reglas_calibradas.json", rules_out)
    return out


def select_ppo():
    meta = json.loads(META.read_text(encoding="utf-8"))
    sel = {}
    from stable_baselines3 import PPO
    from rl_lab.inventory.v2 import PPOBatch
    p = InventoryParams(scenario="estable")
    p.horizon = HORIZON
    rows = []
    for code in meta["productos"]:
        s, _ = product_data(code)
        val = actual_sequences(s, "validacion")
        for run_dir in sorted((EXP2 / "inventory" / "real").glob(f"real_{code}_s*")):
            if not (run_dir / "DONE").exists():
                continue
            best = None
            for ck in sorted(run_dir.glob("checkpoints/ckpt_*.zip")):
                m = run(PPOBatch(PPO.load(ck, device="cpu")), p, val)["profit"].mean()
                rows.append({"stock_code": code, "run": run_dir.name, "checkpoint": ck.name, "val_profit": m})
                if best is None or m > best[1]:
                    best = (str(ck), m)
            sel.setdefault(code, {})[f"PPO_{run_dir.name.split('_')[-1]}"] = (best[0], best[1])
    pd.DataFrame(rows).to_csv(DIR / "validacion_ppo.csv", index=False)
    atomic_write_json(DIR / "seleccion_ppo.json", sel)
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["construir", "evaluar"])
    a = ap.parse_args()
    if a.etapa == "construir":
        m = build()
        print(json.dumps({k: m[k] for k in ("dias_con_ventas", "periodo", "particion")}, indent=1))
        for c, v in m["productos"].items():
            print(c, v["descripcion"], v["unidades_por_lote"], round(v["media_lotes_entrenamiento"], 1), round(v["cv_lotes_entrenamiento"], 2))
    else:
        sel = select_ppo() if (EXP2 / "inventory" / "real").exists() else {}
        out = evaluate_products(sel)
        print(out[out.costos == "base"].groupby(["stock_code", "policy"])["profit"].mean().round(1).unstack())


if __name__ == "__main__":
    main()
