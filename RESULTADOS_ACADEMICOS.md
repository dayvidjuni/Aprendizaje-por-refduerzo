# Resultados académicos, resumen

Versión completa con tablas y figuras: [docs/academic/RESULTADOS_ACADEMICOS.md](docs/academic/RESULTADOS_ACADEMICOS.md).

## Reto 3, DQN vs. Double DQN

| Métrica, evaluación greedy | DQN | Double DQN |
|---|---|---|
| Retorno medio | 237.1 ± 69.7 | 226.9 ± 80.0 |
| Éxito con retorno ≥ 200 | 74.0 % | 76.2 % |
| Aterrizajes en reposo | 75.4 % | 77.2 % |
| Aterrizajes dentro de la plataforma | 69.0 % | 66.2 % |
| Tiempo agotado | 22.4 % | 12.4 % |
| Choques | 2.2 % | 10.4 % |
| Sesgo Q final | −26.0 | −20.0 |

- Para el retorno final, Welch p = 0.698 y d = −0.26 con cinco semillas de entrenamiento por algoritmo. La evidencia es insuficiente para establecer superioridad o equivalencia.
- En las sondas, Q − G observado fue positivo en los checkpoints 50 y 100 y negativo desde el 200. El diagnóstico depende de los estados visitados por cada política y de los retornos observados.
- El episodio 400 obtuvo las medias más altas en la comparación descriptiva de checkpoints sobre 20 semillas por modelo.
- El agente aleatorio obtuvo −172.7.

## Reto 5, PPO vs. (s, S)

| Escenario | (s, S) ajustada | Beneficio PPO | Beneficio (s, S) | PPO / (s, S) |
|---|---|---|---|---|
| Estable | (20, 95) | 6205.5 | 6306.2 | 98.4 % |
| Estacional | (20, 110) | 6172.0 | 6189.4 | 99.7 % |
| Alta | (30, 110) | 10262.0 | 10330.0 | 99.3 % |

- La media de beneficio de (s, S) es mayor en los tres escenarios propios. Las diferencias pareadas son pequeñas en términos relativos y las pruebas están condicionadas a los tres modelos PPO entrenados por escenario.
- PPO mantiene unas 6 unidades más de inventario en el escenario estable.
- Con demanda alta y modelos ajustados en demanda estable, la diferencia media de −0.7 tiene un IC de −29.3 a 27.5.
