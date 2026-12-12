# Resultados académicos, resumen

Versión completa con tablas y figuras: [docs/academic/RESULTADOS_ACADEMICOS.md](docs/academic/RESULTADOS_ACADEMICOS.md).

## Reto 3, DQN vs. Double DQN

| Métrica, evaluación greedy | DQN | Double DQN |
|---|---|---|
| Retorno medio | 237.1 ± 69.7 | 226.9 ± 80.0 |
| Aterrizajes | 74.0 % | 76.2 % |
| Tiempo agotado | 22.4 % | 12.4 % |
| Choques | 2.2 % | 10.4 % |
| Sesgo Q final | −26.0 | −20.0 |

- Ninguna diferencia es estadísticamente significativa, Welch p = 0.70, d = −0.26, cinco semillas por algoritmo.
- Ambas redes sobreestimaron al inicio, entre 20 y 30 puntos en los episodios 50 a 100, y subestimaron después. No se observó la ventaja descrita por van Hasselt et al. en Atari.
- El mejor checkpoint fue el del episodio 400.
- El agente aleatorio obtuvo −172.7.

## Reto 5, PPO vs. (s, S)

| Escenario | (s, S) ajustada | Beneficio PPO | Beneficio (s, S) | PPO / (s, S) |
|---|---|---|---|---|
| Estable | (20, 95) | 6205.5 | 6306.2 | 98.4 % |
| Estacional | (20, 110) | 6172.0 | 6189.4 | 99.7 % |
| Alta | (30, 110) | 10262.0 | 10330.0 | 99.3 % |

- (s, S) gana en los tres escenarios con diferencias pareadas significativas pero pequeñas.
- PPO mantiene unas 6 unidades más de inventario en el escenario estable.
- Al evaluar en demanda alta modelos ajustados para demanda estable, ambos empatan, diferencia −0.7 con IC de −29.3 a 27.5.
