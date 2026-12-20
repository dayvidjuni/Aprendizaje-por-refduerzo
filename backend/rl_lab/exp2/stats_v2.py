import json

import numpy as np
import pandas as pd
from scipy import stats

from rl_lab.exp2.common import EXP2, INV2, LUNAR2, STATS_DIR

OUT = STATS_DIR
B = 10_000


def ci_t(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (x.mean() - h, x.mean() + h)


def boot_ci(x, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(B, len(x))).mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def hier_boot(groups, seed=0):
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(g, float) for g in groups]
    k = len(arrs)
    res = np.empty(2000)
    for b in range(2000):
        idx = rng.integers(k, size=k)
        res[b] = np.mean([rng.choice(arrs[i], size=len(arrs[i])).mean() for i in idx])
    return (float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5)))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def mde_paired(sd_diff, n, alpha=0.05, power=0.8):
    from scipy.optimize import brentq
    def pw(d):
        df = n - 1
        nc = d * np.sqrt(n)
        tc = stats.t.ppf(1 - alpha / 2, df)
        v = 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc)
        return (1.0 if np.isnan(v) else v) - power
    dz = brentq(pw, 0.01, 8)
    return float(dz), float(dz * sd_diff)


def paired(a, b, label=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    t = stats.ttest_rel(a, b) if n > 1 and d.std() > 0 else None
    w = stats.wilcoxon(a, b) if n >= 5 and np.any(d != 0) else None
    sd = d.std(ddof=1) if n > 1 else np.nan
    out = {"n": n, "media_a": float(a.mean()), "media_b": float(b.mean()), "dif_media": float(d.mean()),
           "dif_mediana": float(np.median(d)), "ic95_t": ci_t(d), "ic95_bootstrap": boot_ci(d),
           "t_pareada_p": float(t.pvalue) if t else np.nan, "wilcoxon_p": float(w.pvalue) if w else np.nan,
           "dz_cohen": float(d.mean() / sd) if sd and sd > 0 else np.nan, "victorias_a": int((d > 0).sum()), "derrotas_a": int((d < 0).sum())}
    if n > 2 and sd > 0:
        dz, raw = mde_paired(sd, n)
        out.update({"dz_minimo_detectable_80": dz, "dif_minima_detectable_80": raw})
    if label:
        out["comparacion"] = label
    return out


def split_ci(df):
    df = df.copy()
    for c in list(df.columns):
        vals = df[c].dropna()
        if len(vals) and all(isinstance(v, tuple) and len(v) == 2 for v in vals):
            i = list(df.columns).index(c)
            lo = df[c].apply(lambda v: float(v[0]) if isinstance(v, tuple) else np.nan)
            hi = df[c].apply(lambda v: float(v[1]) if isinstance(v, tuple) else np.nan)
            df = df.drop(columns=c)
            df.insert(i, f"{c}_sup", hi)
            df.insert(i, f"{c}_inf", lo)
    return df


def save_csv(df, name):
    split_ci(df).to_csv(OUT / name, index=False)


def bool_cols(df):
    for c in ("success", "landed", "on_pad", "crash", "timeout", "out_of_bounds", "terminated", "truncated"):
        if c in df:
            df[c] = df[c].astype(str).str.lower().eq("true") | (df[c] == 1)
    return df


LUNAR_METRICS = ["return", "success", "landed", "on_pad", "crash", "timeout", "out_of_bounds", "length", "fuel_proxy", "main_engine_steps", "side_engine_steps"]


def lunar_tables():
    ev = LUNAR2 / "evaluacion"
    df = bool_cols(pd.read_csv(ev / "prueba_principal.csv"))
    res = {}
    per_run = df.groupby(["origen", "algo", "modelo", "train_seed"])[LUNAR_METRICS].mean().reset_index()
    med = df.groupby(["origen", "algo", "modelo", "train_seed"])["return"].median().rename("median_return").reset_index()
    per_run = per_run.merge(med)
    save_csv(per_run, "lunar_prueba_por_semilla.csv")
    rows = []
    for (o, a, m), g in df.groupby(["origen", "algo", "modelo"]):
        runs = g.groupby("train_seed")["return"].mean()
        r = {"origen": o, "algo": a, "modelo": m, "semillas": g["train_seed"].nunique(), "episodios": len(g),
             "retorno_medio": g["return"].mean(), "retorno_mediana": g["return"].median(), "retorno_de_episodios": g["return"].std(),
             "de_entre_semillas": runs.std(), "ic95_semillas_t": ci_t(runs), "ic95_jerarquico": hier_boot([x["return"].values for _, x in g.groupby("train_seed")]) if g["train_seed"].nunique() > 1 else (np.nan, np.nan),
             "pct_retorno_ge_200": g["success"].mean() * 100, "pct_aterrizaje": g["landed"].mean() * 100, "pct_en_plataforma": g["on_pad"].mean() * 100,
             "pct_choque": g["crash"].mean() * 100, "pct_tiempo_agotado": g["timeout"].mean() * 100, "pct_fuera_limites": g["out_of_bounds"].mean() * 100,
             "duracion_media": g["length"].mean(), "combustible_medio": g["fuel_proxy"].mean(),
             "retorno_medio_si_exito": g.loc[g.success, "return"].mean(), "retorno_medio_si_fracaso": g.loc[~g.success, "return"].mean(),
             "p5_retorno": g["return"].quantile(0.05), "p95_retorno": g["return"].quantile(0.95), "min_retorno": g["return"].min(),
             "semillas_resuelven_media100_ge_200": int((g.groupby("train_seed")["return"].apply(lambda x: x.iloc[:100].mean()) >= 200).sum()) if o != "referencia" else 0}
        rows.append(r)
    summ = pd.DataFrame(rows)
    save_csv(summ, "lunar_prueba_resumen.csv")
    comps = []
    for m in ("seleccionado", "ep400", "ep600"):
        sub = per_run[(per_run.origen == "principal") & (per_run.modelo == m)]
        d = sub[sub.algo == "dqn"].set_index("train_seed")
        dd = sub[sub.algo == "ddqn"].set_index("train_seed")
        common = sorted(set(d.index) & set(dd.index))
        for metric in ("return", "success", "crash", "timeout", "on_pad", "fuel_proxy", "length"):
            comps.append({**paired(dd.loc[common, metric], d.loc[common, metric]), "modelo": m, "metrica": metric,
                          "comparacion": "DDQN - DQN"})
    c = pd.DataFrame(comps)
    if len(c):
        c["p_holm_t"] = holm(c["t_pareada_p"].fillna(1))
        c["p_holm_wilcoxon"] = holm(c["wilcoxon_p"].fillna(1))
    save_csv(c, "lunar_comparaciones.csv")
    sub = df[(df.origen == "principal")]
    vd = []
    for (a, m), g in sub.groupby(["algo", "modelo"]):
        within = g.groupby("train_seed")["return"].var().mean()
        between = g.groupby("train_seed")["return"].mean().var()
        vd.append({"algo": a, "modelo": m, "varianza_entre_semillas": between, "varianza_dentro_semilla_episodios": within,
                   "fraccion_entre_semillas": between / (between + within)})
    save_csv(pd.DataFrame(vd), "lunar_descomposicion_varianza.csv")
    res["resumen"] = summ
    res["comparaciones"] = c
    return res


def lunar_training():
    rows = []
    for d in sorted((LUNAR2 / "runs").glob("*_s*")):
        if not (d / "DONE").exists():
            continue
        ep = pd.read_csv(d / "episodes.csv")
        meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
        ma = ep["return"].rolling(100).mean()
        reach = ma[ma >= 200]
        rows.append({"algo": meta["algo"], "train_seed": meta["seed"], "episodios": len(ep), "pasos": int(ep["total_steps"].iloc[-1]),
                     "tiempo_s": float(ep["wall_time"].iloc[-1]), "retorno_ult100": ep["return"].tail(100).mean(),
                     "de_ult100": ep["return"].tail(100).std(), "max_media_movil100": ma.max(),
                     "primer_episodio_media100_ge_200": int(reach.index[0] + 1) if len(reach) else None,
                     "resuelve_criterio_gym_entrenamiento": bool(len(reach)), "caida_desde_max_ma100": float(ma.max() - ma.iloc[-1]),
                     "variacion_abs_media_ma100_ult200": float(ma.tail(200).diff().abs().mean())})
    t = pd.DataFrame(rows)
    save_csv(t, "lunar_entrenamiento_estabilidad.csv")
    return t


def lunar_robustness():
    f = LUNAR2 / "evaluacion" / "robustez_principal.csv"
    if not f.exists():
        return None
    df = bool_cols(pd.read_csv(f))
    per = df.groupby(["condition", "algo", "train_seed"])[["return", "success", "crash", "landed", "fuel_proxy"]].mean().reset_index()
    save_csv(per, "lunar_robustez_por_semilla.csv")
    rows = []
    for (cnd, a), g in per.groupby(["condition", "algo"]):
        rows.append({"condicion": cnd, "algo": a, "retorno_medio": g["return"].mean(), "ic95_semillas": ci_t(g["return"]),
                     "pct_ge_200": g["success"].mean() * 100, "pct_choque": g["crash"].mean() * 100, "pct_aterrizaje": g["landed"].mean() * 100,
                     "masa_factor": df[(df.condition == cnd)]["factor_efectivo"].mean() if "factor_efectivo" in df else np.nan,
                     "viento": df[df.condition == cnd]["wind_power"].iloc[0], "turbulencia": df[df.condition == cnd]["turbulence_power"].iloc[0]})
    summ = pd.DataFrame(rows)
    comps = []
    for cnd, g in per[per.algo != "aleatorio"].groupby("condition"):
        d = g[g.algo == "dqn"].set_index("train_seed")["return"]
        dd = g[g.algo == "ddqn"].set_index("train_seed")["return"]
        common = sorted(set(d.index) & set(dd.index))
        comps.append({**paired(dd[common], d[common]), "condicion": cnd, "comparacion": "DDQN - DQN"})
        for a in (("dqn", "ddqn") if cnd != "estandar" else ()):
            base = per[(per.condition == "estandar") & (per.algo == a)].set_index("train_seed")["return"]
            cur = g[g.algo == a].set_index("train_seed")["return"]
            comps.append({**paired(cur[common], base[common]), "condicion": cnd, "comparacion": f"{a}: condicion - estandar"})
    c = pd.DataFrame(comps)
    c["p_holm_t"] = holm(c["t_pareada_p"].fillna(1))
    save_csv(summ, "lunar_robustez_resumen.csv")
    save_csv(c, "lunar_robustez_comparaciones.csv")
    return summ


def qdiag():
    base = LUNAR2 / "diagnostico_q"
    out = {}
    for f in sorted(base.glob("onpolicy_*.csv")):
        df = pd.read_csv(f)
        agg = df.groupby(["grupo", "algo", "checkpoint", "train_seed"]).agg(
            sum_err=("sum_err", "sum"), sum_abs=("sum_abs", "sum"), sum_sq=("sum_sq", "sum"), n=("n_valid", "sum"),
            over=("n_over", "sum"), under=("n_under", "sum"), term=("terminated", "mean"), q0=("q0", "mean"), g0=("g0", "mean")).reset_index()
        agg["error_firmado"] = agg.sum_err / agg.n
        agg["error_absoluto"] = agg.sum_abs / agg.n
        agg["ecm"] = agg.sum_sq / agg.n
        agg["frac_sobreestimacion"] = agg.over / agg.n
        agg["frac_subestimacion"] = agg.under / agg.n
        save_csv(agg, f"q_{f.stem}_por_semilla.csv")
        rows = []
        for (g, a, c), x in agg.groupby(["grupo", "algo", "checkpoint"]):
            rows.append({"grupo": g, "algo": a, "checkpoint": c, "error_firmado_medio": x.error_firmado.mean(), "ic95": ci_t(x.error_firmado),
                         "error_absoluto_medio": x.error_absoluto.mean(), "ecm_medio": x.ecm.mean(),
                         "frac_sobre": x.frac_sobreestimacion.mean(), "frac_sub": x.frac_subestimacion.mean(), "semillas": len(x),
                         "frac_episodios_terminados": x.term.mean()})
        s = pd.DataFrame(rows)
        save_csv(s, f"q_{f.stem}_resumen.csv")
        out[f.stem] = s
    for f in sorted(base.glob("comunes_*.csv")):
        df = pd.read_csv(f)
        df["policy_key"] = df.grupo + "|" + df.algo + "|" + df.train_seed.astype(str) + "|" + df.checkpoint.astype(str)
        lb = df.groupby(["state_id", "action"]).apply(lambda x: (x.mc_mean - 2 * x.mc_se).max(), include_groups=False).rename("cota_inferior_qstar")
        df = df.merge(lb.reset_index(), on=["state_id", "action"])
        df["err_vs_qpi"] = df.q_est - df.mc_mean
        df["err_vs_cota_qstar"] = df.q_est - df.cota_inferior_qstar
        df["subestima_qstar_demostrado"] = df.err_vs_cota_qstar < 0
        greedy = df[df.action == df.greedy_action]
        rows = []
        for (g, a, c), x in greedy.groupby(["grupo", "algo", "checkpoint"]):
            rows.append({"grupo": g, "algo": a, "checkpoint": c, "q_menos_qpi_accion_greedy": x.err_vs_qpi.mean(),
                         "frac_q_mayor_qpi": (x.err_vs_qpi > 0).mean(), "q_menos_cota_qstar": x.err_vs_cota_qstar.mean(),
                         "frac_subestimacion_qstar_demostrada": x.subestima_qstar_demostrado.mean(), "n": len(x)})
        s = pd.DataFrame(rows)
        save_csv(s, f"q_{f.stem}_resumen.csv")
        save_csv(df, f"q_{f.stem}_detalle.csv")
        per = greedy.groupby(["grupo", "algo", "checkpoint", "train_seed"])[["err_vs_qpi", "err_vs_cota_qstar"]].mean().reset_index()
        comps = []
        for (g, c), x in per.groupby(["grupo", "checkpoint"]):
            a = x[x.algo == "ddqn"].set_index("train_seed")
            b = x[x.algo == "dqn"].set_index("train_seed")
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 3 or c == 0:
                continue
            for m in ("err_vs_qpi", "err_vs_cota_qstar"):
                comps.append({**paired(a.loc[common, m], b.loc[common, m]), "grupo": g, "checkpoint": c, "metrica": m, "comparacion": "DDQN - DQN"})
        if comps:
            cp = pd.DataFrame(comps)
            cp["p_holm_t"] = holm(cp["t_pareada_p"].fillna(1))
            save_csv(cp, f"q_{f.stem}_comparaciones.csv")
        out[f.stem] = s
    return out


INV_METRICS = ["profit", "revenue", "purchase_cost", "order_cost", "holding_cost", "penalty", "salvage", "service_level", "avg_inventory",
               "unmet", "sold", "demand", "orders"]


def inv_tables(variants=("estable", "estacional", "alta")):
    all_rows, comps = [], []
    dp_exp = {}
    for v in variants:
        f = INV2 / "prueba" / f"episodios_{v}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        df["pid"] = df.policy
        mask = df.family.isin(["ppo", "ppo_historico"])
        df.loc[mask, "pid"] = df.loc[mask, "policy"] + "|" + df.loc[mask, "grupo"].fillna("hist") + "|s" + df.loc[mask, "ppo_seed"].astype("Int64").astype(str)
        dpf = INV2.parent / "inventory" / "dp" / f"{v.split('_')[0]}.json"
        dp_mean = df[df.policy == "PD_optima"].set_index("seed")["profit"] if (df.policy == "PD_optima").any() else None
        if dpf.exists():
            dp_exp[v] = json.loads(dpf.read_text(encoding="utf-8")).get("0", {}).get("beneficio_esperado_optimo")
        for (pol, grp), g in df.groupby(["policy", df.get("grupo", pd.Series(index=df.index)).fillna("-")]):
            per_seed = g.groupby(g["ppo_seed"].fillna(-1))["profit"].mean() if "ppo_seed" in g else g["profit"]
            r = {"variante": v, "politica": pol, "grupo": grp, "modelos": int(g["ppo_seed"].nunique()) if g["ppo_seed"].notna().any() else 1,
                 "episodios": len(g)}
            for m in INV_METRICS:
                r[m] = g[m].mean()
            r["profit_de_episodios"] = g["profit"].std()
            r["profit_de_entre_modelos"] = per_seed.std() if len(per_seed) > 1 else 0.0
            r["ic95_profit_modelos_t"] = ci_t(per_seed) if len(per_seed) > 1 else ci_t(g["profit"])
            if dp_mean is not None:
                base = g.groupby("seed")["profit"].mean()
                diff = (dp_mean.loc[base.index] - base)
                r["brecha_vs_PD_simulada"] = diff.mean()
                r["brecha_pct_vs_PD_simulada"] = 100 * diff.mean() / dp_mean.loc[base.index].mean()
                r["pct_del_optimo_simulado"] = 100 * base.mean() / dp_mean.loc[base.index].mean()
            if v in dp_exp and dp_exp[v]:
                r["optimo_esperado_PD"] = dp_exp[v]
                r["pct_del_optimo_esperado"] = 100 * r["profit"] / dp_exp[v]
            all_rows.append(r)
        ppo = df[(df.policy == "PPO_seleccionado") & (df.grupo == "ppo")]
        seeds = sorted(ppo.ppo_seed.dropna().unique())
        for rule in ("sS_fija", "sS_semanal", "sS_horizonte", "PD_optima"):
            if not (df.policy == rule).any() or not seeds:
                continue
            rv = df[df.policy == rule].set_index("seed")["profit"]
            per_seed_diff = []
            for sd in seeds:
                pv = ppo[ppo.ppo_seed == sd].set_index("seed")["profit"]
                d = pv - rv.loc[pv.index]
                per_seed_diff.append(d.mean())
                comps.append({"variante": v, "comparacion": f"PPO_s{int(sd)} - {rule}", "nivel": "episodios_condicional_al_modelo",
                              "n": len(d), "dif_media": d.mean(), "ic95_bootstrap": boot_ci(d.values, int(sd)),
                              "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else np.nan, "victorias_ppo": int((d > 0).sum())})
            x = np.array(per_seed_diff)
            t = stats.ttest_1samp(x, 0) if len(x) > 1 else None
            comp = {"variante": v, "comparacion": f"PPO - {rule}", "nivel": "semillas_de_entrenamiento", "n": len(x), "dif_media": x.mean(),
                    "ic95_t": ci_t(x), "ic95_bootstrap": boot_ci(x), "t_p": float(t.pvalue) if t else np.nan,
                    "wilcoxon_p": float(stats.wilcoxon(x).pvalue) if len(x) >= 5 and np.any(x != 0) else np.nan,
                    "dz": x.mean() / x.std(ddof=1) if len(x) > 1 and x.std() > 0 else np.nan, "semillas_ppo_ganan": int((x > 0).sum())}
            if len(x) > 2 and x.std() > 0:
                comp["dz_minimo_detectable_80"], comp["dif_minima_detectable_80"] = mde_paired(x.std(ddof=1), len(x))
            comps.append(comp)
    summ = pd.DataFrame(all_rows)
    c = pd.DataFrame(comps)
    if len(c):
        lvl = c.nivel == "semillas_de_entrenamiento"
        c.loc[lvl, "p_holm_t"] = holm(c.loc[lvl, "t_p"].fillna(1))
    save_csv(summ, "inventario_prueba_resumen.csv")
    save_csv(c, "inventario_comparaciones.csv")
    return summ, c


def inv_generic(variants, name):
    rows = []
    for v in variants:
        f = INV2 / "prueba" / f"episodios_{v}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        for pol, g in df.groupby("policy"):
            per_seed = g.groupby(g["ppo_seed"].fillna(-1))["profit"].mean()
            r = {"variante": v, "politica": pol, "modelos": len(per_seed), "episodios": len(g)}
            for m in INV_METRICS:
                if m in g:
                    r[m] = g[m].mean()
            r["ic95_profit_modelos_t"] = ci_t(per_seed) if len(per_seed) > 1 else ci_t(g["profit"])
            for k in ("A", "B"):
                if f"profit_{k}" in g:
                    r[f"profit_{k}"] = g[f"profit_{k}"].mean()
                    r[f"service_level_{k}"] = g[f"service_level_{k}"].mean()
            rows.append(r)
    t = pd.DataFrame(rows)
    save_csv(t, f"{name}.csv")
    return t


def inv_ablation_comparisons(pairs=(("estacional_sin_semana", "estacional"), ("estacional_inicio_aleatorio_sin_semana", "estacional_inicio_aleatorio")),
                             variants=("estacional_sin_semana", "estacional_inicio_aleatorio", "estacional_inicio_aleatorio_sin_semana"),
                             name="inventario_ablacion_comparaciones.csv"):
    def load(v):
        f = INV2 / "prueba" / f"episodios_{v}.csv"
        return pd.read_csv(f) if f.exists() else None

    def ppo_seed_means(df):
        g = df[df.policy == "PPO_seleccionado"]
        return g.groupby("ppo_seed")["profit"].mean()

    rows = []
    for a, b in pairs:
        da, db = load(a), load(b)
        if da is None or db is None:
            continue
        sa, sb = ppo_seed_means(da), ppo_seed_means(db)
        common = sa.index.intersection(sb.index)
        rows.append({**paired(sa[common], sb[common]), "comparacion": f"PPO {a} - PPO {b} (mismas semillas de entrenamiento)"})
    for v in variants:
        d = load(v)
        if d is None:
            continue
        ppo = d[d.policy == "PPO_seleccionado"]
        for rule in ["sS_fija", "sS_semanal", "sS_horizonte", "PD_optima"]:
            r = d[d.policy == rule].set_index("seed")["profit"]
            if r.empty:
                continue
            m = ppo.merge(r.rename("rule"), left_on="seed", right_index=True)
            per = m.groupby("ppo_seed")[["profit", "rule"]].mean()
            rows.append({**paired(per["profit"], per["rule"]), "comparacion": f"{v}: PPO_seleccionado - {rule}"})
    if not rows:
        return None
    c = pd.DataFrame(rows)
    c["p_holm_t"] = holm(c["t_pareada_p"].fillna(1))
    save_csv(c, name)
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    for name, fn in [("lunar", lunar_tables), ("lunar_entrenamiento", lunar_training), ("lunar_robustez", lunar_robustness), ("q", qdiag),
                     ("inventario", inv_tables)]:
        try:
            fn()
            done[name] = "ok"
        except FileNotFoundError as e:
            done[name] = f"pendiente: {e.filename}"
    inv_generic(["estacional", "estacional_sin_semana", "estacional_inicio_aleatorio", "estacional_inicio_aleatorio_sin_semana"], "inventario_ablacion")
    inv_ablation_comparisons()
    hpo_final()
    real_tables()
    inv_ablation_comparisons((), ("estacional_entrega1", "estacional_entrega3", "multiproducto"), "inventario_extensiones_comparaciones.csv")
    inv_generic(["estacional", "estacional_entrega1", "estacional_entrega3", "multiproducto"], "inventario_extensiones")
    print(json.dumps(done, indent=1))



def hpo_final():
    from scipy import stats as st
    rows = []
    ev = LUNAR2 / "evaluacion"
    sel = json.loads((EXP2 / "hpo" / "seleccion_final_hiperparametros.json").read_text(encoding="utf-8"))
    base = pd.read_csv(ev / "prueba_principal.csv")
    for algo in ("dqn", "ddqn"):
        g = sel[f"lunar_{algo}"]["elegida"]
        if g in (None, "principal") or not (ev / f"prueba_{g}.csv").exists():
            continue
        new = pd.read_csv(ev / f"prueba_{g}.csv")
        for modelo in ("seleccionado", "ep400", "ep600"):
            a = new[(new.algo == algo) & (new.modelo == modelo)].groupby("train_seed")["return"].mean()
            b = base[(base.algo == algo) & (base.modelo == modelo)].groupby("train_seed")["return"].mean()
            w = st.ttest_ind(a, b, equal_var=False)
            rows.append({"algo": algo, "modelo": modelo, "configuracion": g, "semillas_config": len(a), "media_config": a.mean(), "ic95_config": ci_t(a),
                         "semillas_original": len(b), "media_original": b.mean(), "ic95_original": ci_t(b), "dif_media": a.mean() - b.mean(),
                         "welch_p": float(w.pvalue)})
    t = pd.DataFrame(rows)
    if len(t):
        save_csv(t, "hiperparametros_prueba_final.csv")
    return t


def real_tables():
    f = EXP2 / "datos_reales" / "evaluacion_prueba.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, dtype={"stock_code": str})
    d["politica"] = d.policy.where(~d.policy.str.startswith("PPO_"), "PPO")
    g = d.groupby(["stock_code", "costos", "politica", "policy"])[["profit", "service_level", "avg_inventory", "orders", "unmet"]].mean().reset_index()
    rows = []
    for (code, cost, pol), x in g.groupby(["stock_code", "costos", "politica"]):
        r = {"producto": code, "costos": cost, "politica": pol, "modelos": len(x), "profit": x.profit.mean(),
             "profit_min_modelos": x.profit.min(), "profit_max_modelos": x.profit.max(), "service_level": x.service_level.mean(),
             "avg_inventory": x.avg_inventory.mean(), "orders": x.orders.mean(), "unmet": x.unmet.mean()}
        rows.append(r)
    t = pd.DataFrame(rows)
    t["rango_en_producto"] = t.groupby(["producto", "costos"])["profit"].rank(ascending=False).astype(int)
    save_csv(t[t.costos == "base"].drop(columns="costos"), "datos_reales_resumen.csv")
    save_csv(t, "datos_reales_sensibilidad.csv")
    best_rule = t[t.politica.isin(["sS_fija", "sS_semanal"])].groupby(["producto", "costos"])["profit"].max().rename("mejor_regla")
    ppo = t[t.politica == "PPO"].set_index(["producto", "costos"])["profit"].rename("ppo")
    dp = t[t.politica == "PD_modelo_empirico"].set_index(["producto", "costos"])["profit"].rename("pd_modelo")
    c = pd.concat([ppo, best_rule, dp], axis=1).reset_index()
    c["ppo_menos_mejor_regla"] = c.ppo - c.mejor_regla
    c["ppo_menos_pd_modelo"] = c.ppo - c.pd_modelo
    save_csv(c, "datos_reales_comparaciones.csv")
    return t


if __name__ == "__main__":
    main()
