# Experimentos

Registro de todo lo ejecutado. Detalle por corrida en [docs/academic/REGISTRO_ENTRENAMIENTOS.md](docs/academic/REGISTRO_ENTRENAMIENTOS.md) e hiperparámetros en [docs/academic/HIPERPARAMETROS.csv](docs/academic/HIPERPARAMETROS.csv).

## Reto 3, LunarLander-v3

| Elemento | Valor |
|---|---|
| Algoritmos | DQN, Double DQN, misma implementación salvo el objetivo |
| Semillas de entrenamiento | 0 a 4 por algoritmo, 10 corridas |
| Episodios | 600 por corrida |
| Semilla de cada episodio | semilla × 100000 + índice |
| Sondas de sesgo Q | 10 episodios greedy, semillas 50000–50009, en cada checkpoint |
| Checkpoints | 0, 50, 100, 200, 300, 400, 500, 600 |
| Evaluación final | greedy, semillas 10000–10099, por cada corrida |
| Evaluación de checkpoints | greedy, semillas 10000–10019 |
| Línea base | agente aleatorio en las mismas 100 semillas |
| Estadística | unidad de análisis la media por semilla; Welch, Mann-Whitney, d de Cohen, IC bootstrap |

Salidas: `experiments/lunar/runs/{algo}_s{seed}/` con episodes.csv, probes.csv, config.json y checkpoints; `experiments/lunar/results/` con resúmenes y `statistical_tests.json`; `experiments/lunar/replays/` con episodios para la web.

## Reto 5, inventarios

| Elemento | Valor |
|---|---|
| Escenarios | estable λ = 20, estacional λ por día de la semana, alta λ = 32 |
| PPO | 600 000 pasos, semillas 0, 1 y 2 por escenario, 9 modelos |
| Ajuste de (s, S) | búsqueda en rejilla con semillas 10000–10099 |
| Evaluación | semillas 900000–900199, misma demanda para todas las políticas |
| Robustez | PPO y (s, S) entrenados en estable, evaluados en alta y estacional |
| Estadística | diferencias pareadas, t pareada, Wilcoxon, IC bootstrap |

Salidas: `experiments/inventory/ppo/{escenario}_s{seed}/` y `experiments/inventory/results/`.

## Cómo repetir

Ver la sección de reproducción en [README.md](README.md). Todas las semillas están fijadas; el mismo equipo y versiones dan los mismos números. Entre equipos distintos puede haber diferencias pequeñas por operaciones de punto flotante.
