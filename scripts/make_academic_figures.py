import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from rl_lab.inventory.env import InventoryEnv, InventoryParams
from rl_lab.lunar.agent import DQNConfig
from rl_lab.inventory.train_ppo import PPO_CONFIG

LUNAR = ROOT / "experiments" / "lunar"
INV = ROOT / "experiments" / "inventory"
OUT = ROOT / "docs" / "academic"
FIG = OUT / "figuras"
TAB = OUT / "tablas"

C = {"dqn": "#b5552f", "ddqn": "#00839e", "sS": "#a87a00", "PPO": "#b5552f", "random": "#7a776b", "ink": "#292923", "grid": "#e3dccd"}
NAME = {"dqn": "DQN", "ddqn": "Double DQN"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#55534a", "axes.labelcolor": C["ink"], "xtick.color": "#55534a", "ytick.color": "#55534a",
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "legend.frameon": False, "axes.titleweight": "bold",
    "axes.titlesize": 11.5,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figura", name)


def lunar_episodes():
    rows = []
    for run in sorted((LUNAR / "runs").iterdir()):
        if not (run / "DONE").exists():
            continue
        d = pd.read_csv(run / "episodes.csv")
        algo, seed = run.name.rsplit("_s", 1)
        d["algo"], d["train_seed"] = algo, int(seed)
        d["ma100"] = d["return"].rolling(100, min_periods=1).mean()
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def probes():
    rows = []
    for f in (LUNAR / "runs").glob("*/probes.csv"):
        d = pd.read_csv(f)
        algo, seed = f.parent.name.rsplit("_s", 1)
        d["algo"], d["train_seed"] = algo, int(seed)
        d["q_matched"] = d["mean_g"] + d["q_bias"]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def smooth(y, w=20):
    return pd.Series(y).rolling(w, min_periods=1).mean().values


def lunar_figures():
    ep = lunar_episodes()
    ep.to_csv(LUNAR / "results" / "training_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for a in ("dqn", "ddqn"):
        g = ep[ep.algo == a].groupby("episode")["ma100"]
        m, lo, hi = g.mean(), g.min(), g.max()
        ax.fill_between(m.index, lo, hi, color=C[a], alpha=0.15, lw=0)
        ax.plot(m.index, m, color=C[a], lw=2, label=f"{NAME[a]}, media de 5 semillas")
    ax.axhline(200, color="#55534a", ls=":", lw=1)
    ax.text(5, 205, "umbral de 200 puntos", fontsize=8.5, color="#55534a")
    ax.set(xlabel="Episodio de entrenamiento", ylabel="Recompensa, media móvil de 100 episodios", xlim=(0, 600))
    ax.legend(loc="lower right")
    save(fig, "fig01_curva_aprendizaje")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, a in zip(axes, ("dqn", "ddqn")):
        for s, g in ep[ep.algo == a].groupby("train_seed"):
            ax.plot(g["episode"], g["ma100"], lw=1.4, label=f"semilla {s}", alpha=0.9)
        ax.axhline(200, color="#55534a", ls=":", lw=1)
        ax.set(title=NAME[a], xlabel="Episodio")
    axes[0].set_ylabel("Media móvil de 100 episodios")
    axes[1].legend(fontsize=8, loc="lower right")
    save(fig, "fig02_curvas_por_semilla")

    pr = probes()
    g = pr.groupby(["algo", "episode"]).agg(bias=("q_bias", "mean"), sd=("q_bias", "std"), q=("q_matched", "mean"), G=("mean_g", "mean")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for a in ("dqn", "ddqn"):
        s = g[(g.algo == a) & (g.episode > 0)]
        off = -6 if a == "dqn" else 6
        axes[0].errorbar(s.episode + off, s.bias, yerr=s.sd, color=C[a], marker="o", lw=2, capsize=3, label=NAME[a])
        axes[1].plot(s.episode, s.q, color=C[a], marker="o", lw=2, label=f"{NAME[a]}, Q predicho")
        axes[1].plot(s.episode, s.G, color=C[a], marker="o", mfc="white", ls="--", lw=2, label=f"{NAME[a]}, retorno observado")
    axes[0].axhline(0, color="#55534a", lw=1)
    axes[0].set(xlabel="Checkpoint, episodio", ylabel="Q predicho − retorno observado", title="a) Sesgo medio de Q")
    axes[1].set(xlabel="Checkpoint, episodio", ylabel="Media por episodio en los mismos pasos", title="b) Q predicho y retorno descontado")
    axes[0].legend()
    axes[1].legend(fontsize=8)
    save(fig, "fig03_sesgo_q")

    ck = pd.read_csv(LUNAR / "results" / "checkpoint_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for a in ("dqn", "ddqn"):
        s = ck[ck.algo == a]
        axes[0].plot(s.checkpoint, s.mean_return, color=C[a], marker="o", lw=2, label=NAME[a])
        axes[1].plot(s.checkpoint, s.success_rate * 100, color=C[a], marker="o", lw=2, label=NAME[a])
    axes[0].set(xlabel="Checkpoint, episodio", ylabel="Recompensa media greedy", title="a) Recompensa")
    axes[1].set(xlabel="Checkpoint, episodio", ylabel="% episodios con retorno ≥ 200", title="b) Tasa de éxito", ylim=(0, 100))
    axes[0].legend()
    save(fig, "fig04_checkpoints")

    fin = pd.read_csv(LUNAR / "results" / "final_eval_episodes.csv")
    rnd = pd.read_csv(LUNAR / "results" / "random_eval_episodes.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    order = ["aterrizaje", "tiempo_agotado", "choque", "fuera_de_limites"]
    labels = {"aterrizaje": "Aterrizaje", "tiempo_agotado": "Tiempo agotado", "choque": "Choque", "fuera_de_limites": "Fuera de límites"}
    colors = {"aterrizaje": "#76876a", "tiempo_agotado": "#d6aa57", "choque": "#b5552f", "fuera_de_limites": "#55534a"}
    groups = {"DQN": fin[fin.algo == "dqn"], "Double DQN": fin[fin.algo == "ddqn"], "Aleatorio": rnd}
    left = np.zeros(3)
    for o in order:
        vals = np.array([(d.outcome == o).mean() * 100 for d in groups.values()])
        ax.barh(list(groups), vals, left=left, color=colors[o], label=labels[o], edgecolor="white", lw=1.5)
        for i, v in enumerate(vals):
            if v > 6:
                ax.text(left[i] + v / 2, i, f"{v:.0f} %", ha="center", va="center", color="white", fontsize=9)
        left += vals
    ax.set(xlabel="% de episodios de evaluación", xlim=(0, 100))
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(axis="y", visible=False)
    save(fig, "fig05_resultados_episodios")

    by_run = pd.read_csv(LUNAR / "results" / "final_summary_by_run.csv")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, a in enumerate(("dqn", "ddqn")):
        s = by_run[by_run.algo == a]
        x = np.full(len(s), i) + np.linspace(-0.12, 0.12, len(s))
        ax.scatter(x, s.mean_return, color=C[a], s=60, zorder=3, edgecolor="white", lw=1.5)
        for xi, (_, r) in zip(x, s.iterrows()):
            ax.text(xi + 0.04, r.mean_return, f"s{int(r.train_seed)}", fontsize=8, va="center", color="#55534a")
        ax.hlines(s.mean_return.mean(), i - 0.25, i + 0.25, color=C[a], lw=2.5)
    ax.set_xticks([0, 1], ["DQN", "Double DQN"])
    ax.set(ylabel="Recompensa media de evaluación", xlim=(-0.6, 1.6))
    save(fig, "fig06_resultado_por_semilla")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for a in ("dqn", "ddqn"):
        s = ep[ep.algo == a].groupby("episode").agg(loss=("loss", "mean"), q=("mean_q_max", "mean"), length=("length", "mean"))
        axes[0].plot(s.index, smooth(s.loss), color=C[a], lw=1.8, label=NAME[a])
        axes[1].plot(s.index, smooth(s.q), color=C[a], lw=1.8, label=NAME[a])
        axes[2].plot(s.index, smooth(s.length), color=C[a], lw=1.8, label=NAME[a])
    axes[0].set(title="a) Pérdida de Huber", xlabel="Episodio")
    axes[1].set(title="b) Valor Q máximo medio", xlabel="Episodio")
    axes[2].set(title="c) Duración del episodio, pasos", xlabel="Episodio")
    axes[0].legend()
    save(fig, "fig07_perdida_q_duracion")

    fig, ax = plt.subplots(figsize=(6, 2.8))
    e = ep[(ep.algo == "dqn") & (ep.train_seed == 0)]
    ax.plot(e.episode, e.epsilon, color=C["ink"], lw=2)
    ax.set(xlabel="Episodio", ylabel="ε", title="Exploración ε, idéntica en ambos algoritmos")
    save(fig, "fig08_epsilon")


def inventory_figures():
    df = pd.read_csv(INV / "results" / "eval_episodes.csv")
    tests = json.loads((INV / "results" / "statistical_tests.json").read_text(encoding="utf-8"))
    tuned = json.loads((INV / "results" / "ss_tuned.json").read_text(encoding="utf-8"))["best"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=False)
    for ax, sc in zip(axes, ["estable", "estacional", "alta"]):
        for sd in (0, 1, 2):
            p = INV / "ppo" / f"{sc}_s{sd}" / "training.csv"
            t = pd.read_csv(p)
            t["b"] = (t.timesteps // 20000) * 20000
            g = t.groupby("b").profit.mean()
            ax.plot(g.index / 1000, g.values, lw=1.6, color=["#b5552f", "#00839e", "#a87a00"][sd], label=f"semilla {sd}")
        ax.axhline(tuned[sc]["mean_profit"], color="#55534a", ls=":", lw=1.2)
        ax.text(5, tuned[sc]["mean_profit"], "(s, S) en calibración", fontsize=8, va="bottom", color="#55534a")
        ax.set(title=f"Escenario {sc}", xlabel="Miles de pasos")
        lo = tuned[sc]["mean_profit"]
        ax.set_ylim(lo - 1500, lo + 400)
    axes[0].set_ylabel("Beneficio por episodio, u.m.")
    axes[0].legend(fontsize=8, loc="lower right")
    save(fig, "fig09_entrenamiento_ppo")

    same = df[df.train_scenario == df.eval_scenario]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    scen = ["estable", "estacional", "alta"]
    w = 0.36
    for i, pol in enumerate(["PPO", "sS"]):
        means, errs = [], []
        for sc in scen:
            d = same[(same.train_scenario == sc) & (same.policy == pol)]
            v = d.groupby("seed").profit.mean()
            means.append(v.mean())
            errs.append(1.96 * v.std() / np.sqrt(len(v)))
        ax.bar(np.arange(3) + (i - 0.5) * w, means, w, yerr=errs, color=C[pol], label="PPO, media de 3 semillas" if pol == "PPO" else "(s, S) ajustada", edgecolor="white", lw=1.5, capsize=3)
        for x, m in zip(np.arange(3) + (i - 0.5) * w, means):
            ax.text(x, m + 150, f"{m:,.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(3), scen)
    ax.set(ylabel="Beneficio medio por episodio, u.m.")
    ax.legend(loc="upper left")
    save(fig, "fig10_beneficio_escenarios")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    for ax, sc in zip(axes, scen):
        g = same[same.train_scenario == sc]
        ss = g[g.policy == "sS"].sort_values("seed").profit.values
        pp = g[g.policy == "PPO"].groupby("seed").profit.mean().sort_index().values
        diff = pp - ss
        ax.hist(diff, bins=30, color="#00839e", alpha=0.85, edgecolor="white")
        ax.axvline(0, color="#292923", lw=1)
        ax.axvline(diff.mean(), color="#b5552f", lw=2, ls="--")
        t = tests[f"{sc}->{sc}"]["PPO_media_semillas_vs_sS"]
        ax.set(title=f"{sc}: media {t['mean_diff']:.1f} [{t['ci95_low']:.1f}; {t['ci95_high']:.1f}]", xlabel="PPO − (s, S), u.m. por episodio")
    axes[0].set_ylabel("Episodios")
    save(fig, "fig11_diferencia_pareada")

    pooled = pd.read_csv(INV / "results" / "summary_pooled.csv")
    p2 = pooled[(pooled.train_scenario == pooled.eval_scenario) & (pooled.policy != "aleatoria")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    comps = [("purchase_cost", "Adquisición", "#b5552f"), ("order_cost", "Pedidos", "#a87a00"), ("holding_cost", "Almacenamiento", "#00839e"), ("penalty", "Penalización", "#55534a")]
    labels = [f"{r.train_scenario}\n{'PPO' if r.policy == 'PPO' else '(s, S)'}" for r in p2.itertuples()]
    bottom = np.zeros(len(p2))
    for k, lab, col in comps[1:]:
        ax.bar(labels, p2[k].values, bottom=bottom, color=col, label=lab, edgecolor="white", lw=1.2)
        bottom += p2[k].values
    ax.set(ylabel="u.m. por episodio", title="Costos operativos, sin incluir la compra de mercadería")
    ax.legend(ncol=3)
    save(fig, "fig12_costos")

    tune = pd.read_csv(INV / "results" / "ss_grid_estable.csv")
    pv = tune.pivot(index="S", columns="s", values="mean_profit")
    pv = pv.loc[pv.index >= 40, [c for c in pv.columns if c <= 60]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.imshow(pv.values, aspect="auto", origin="lower", cmap="YlOrBr", extent=[pv.columns.min() - 2.5, pv.columns.max() + 2.5, pv.index.min() - 2.5, pv.index.max() + 2.5])
    b = tuned["estable"]
    ax.scatter([b["s"]], [b["S"]], marker="*", s=180, color="#292923")
    ax.set(xlabel="s, punto de reorden", ylabel="S, nivel objetivo", title="Ajuste de (s, S), escenario estable")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Beneficio medio en calibración")
    save(fig, "fig13_ajuste_ss")

    traces = json.loads((INV / "traces" / "estable.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    k = next(iter(traces)).split("_")[1]
    days = [d["day"] + 1 for d in traces[f"PPO_{k}"]["days"]]
    ax.bar(days, [d["demand"] for d in traces[f"PPO_{k}"]["days"]], color="#e0d8c6", label="Demanda")
    for pol, col, lab in (("PPO", C["PPO"], "Inventario PPO"), ("sS", C["sS"], "Inventario (s, S)")):
        ax.step(days, [d["inventory_end"] for d in traces[f"{pol}_{k}"]["days"]], where="mid", color=col, lw=2, label=lab)
    ax.set(xlabel="Día", ylabel="Unidades", title=f"Episodio de ejemplo, escenario estable, semilla {k}")
    ax.legend(ncol=3)
    save(fig, "fig14_trayectoria_inventario")


def tables():
    TAB.mkdir(parents=True, exist_ok=True)
    fa = pd.read_csv(LUNAR / "results" / "final_summary_by_algo.csv")
    fa.round(3).to_csv(TAB / "tabla_lunar_final.csv", index=False)
    pd.read_csv(LUNAR / "results" / "final_summary_by_run.csv").round(3).to_csv(TAB / "tabla_lunar_por_semilla.csv", index=False)
    pd.read_csv(LUNAR / "results" / "training_summary.csv").round(2).to_csv(TAB / "tabla_lunar_entrenamiento.csv", index=False)
    pd.read_csv(LUNAR / "results" / "checkpoint_summary.csv").round(3).to_csv(TAB / "tabla_lunar_checkpoints.csv", index=False)
    pr = probes()
    pr.groupby(["algo", "episode"]).agg(q_bias=("q_bias", "mean"), q_bias_sd=("q_bias", "std"), q_pred=("q_matched", "mean"), g_obs=("mean_g", "mean"), q0=("q0", "mean"), g0=("g0", "mean")).round(2).reset_index().to_csv(TAB / "tabla_lunar_sesgo_q.csv", index=False)
    s = pd.read_csv(INV / "results" / "summary_by_policy.csv")
    s.round(2).to_csv(TAB / "tabla_inventario_por_politica.csv", index=False)
    tests = json.loads((INV / "results" / "statistical_tests.json").read_text(encoding="utf-8"))
    rows = [{"comparacion": k, "modelo": m, **v} for k, d in tests.items() for m, v in d.items()]
    pd.DataFrame(rows).round(4).to_csv(TAB / "tabla_inventario_pruebas.csv", index=False)
    lt = json.loads((LUNAR / "results" / "statistical_tests.json").read_text(encoding="utf-8"))
    rows = [{"variable": k, **v} for k, v in lt.items() if isinstance(v, dict) and "welch_p" in v]
    pd.DataFrame(rows).round(4).to_csv(TAB / "tabla_lunar_pruebas.csv", index=False)


def hyperparams():
    cfg = DQNConfig().to_dict()
    rows = [{"reto": "3", "algoritmo": "DQN y Double DQN", "parametro": k, "valor": str(v)} for k, v in cfg.items() if k != "algo"]
    rows += [{"reto": "3", "algoritmo": "DQN y Double DQN", "parametro": "training_seeds", "valor": "0,1,2,3,4"},
             {"reto": "3", "algoritmo": "evaluacion", "parametro": "final_eval_seeds", "valor": "10000-10099"},
             {"reto": "3", "algoritmo": "evaluacion", "parametro": "checkpoint_eval_seeds", "valor": "10000-10019"}]
    rows += [{"reto": "5", "algoritmo": "PPO", "parametro": k, "valor": str(v)} for k, v in PPO_CONFIG.items()]
    rows += [{"reto": "5", "algoritmo": "PPO", "parametro": "training_seeds", "valor": "0,1,2 por escenario"}]
    rows += [{"reto": "5", "algoritmo": "entorno", "parametro": k, "valor": str(v)} for k, v in InventoryParams().to_dict().items() if k not in ("scenario", "lambdas")]
    rows += [{"reto": "5", "algoritmo": "(s, S)", "parametro": "tuning_seeds", "valor": "10000-10099"},
             {"reto": "5", "algoritmo": "evaluacion", "parametro": "eval_seeds", "valor": "900000-900199"}]
    pd.DataFrame(rows).to_csv(OUT / "HIPERPARAMETROS.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    lunar_figures()
    inventory_figures()
    tables()
    hyperparams()
