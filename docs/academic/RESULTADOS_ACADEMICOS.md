# Resultados académicos, evidencia para el ensayo

Todos los valores proceden de archivos generados por los experimentos. La columna Fuente indica el archivo exacto. Fecha de ejecución: 12 de diciembre de 2026.

## Reto 3 · DQN vs. Double DQN en LunarLander-v3

### Diseño

- 2 algoritmos × 5 semillas de entrenamiento, 0 a 4, × 600 episodios. Ningún entrenamiento se acortó.
- Misma inicialización de la red y mismas condiciones iniciales por episodio para ambos algoritmos con la misma semilla.
- Evaluación final greedy: 100 episodios por modelo, semillas 10 000 a 10 099, comunes.
- Evaluación de checkpoints: 20 episodios por checkpoint, semillas 10 000 a 10 019.
- Sondeo de sesgo Q: 10 episodios por checkpoint, semillas 50 000 a 50 009.

### Resultados principales

| Métrica | DQN | Double DQN | Aleatorio | Fuente |
|---|---|---|---|---|
| Recompensa media de evaluación | 237.1 | 226.9 | −172.7 | experiments/lunar/results/final_summary_by_algo.csv |
| Desviación estándar entre episodios | 69.7 | 80.0 | 105.5 | ídem |
| Éxito, retorno ≥ 200 | 74.0 % | 76.2 % | 0 % | ídem |
| Aterrizaje en reposo | 75.4 % | 77.2 % | 0 % | ídem |
| Aterrizaje en plataforma | 69.0 % | 66.2 % | 0 % | ídem |
| Choques | 2.2 % | 10.4 % | 92.0 % | ídem |
| Tiempo agotado | 22.4 % | 12.4 % | 0 % | ídem |
| Sesgo Q − G final | −26.0 | −20.0 | n.a. | ídem |
| Media últimos 100 ep. de entrenamiento | 266.5 | 251.8 | | experiments/lunar/results/training_summary.csv |
| Éxito últimos 100 ep. de entrenamiento | 98.2 % | 92.0 % | | ídem |
| Primer episodio con media móvil ≥ 200, promedio | 271.4 | 270.6 | | ídem |
| Tiempo de entrenamiento, s | 832 | 885 | | ídem |
| Pasos de entorno, promedio | 232 567 | 235 355 | | ídem |

### Pruebas estadísticas, n = 5 por grupo

| Variable | Diferencia DDQN − DQN | p Welch | p Mann-Whitney | d de Cohen |
|---|---|---|---|---|
| Recompensa de evaluación | −10.2 | 0.698 | 0.841 | −0.26 |
| Tasa de éxito | +0.022 | 0.859 | 0.675 | 0.12 |
| Sesgo Q | +6.0 | 0.629 | 0.690 | 0.32 |
| Recompensa últimos 100 ep. | −14.7 | 0.211 | 0.095 | −0.93 |

Prueba pareada por semilla de entrenamiento: t pareada p = 0.642, Wilcoxon p = 1.0. IC 95 % bootstrap de la media de recompensa: DQN 217.6 a 257.5; DDQN 185.4 a 258.0. Fuente: experiments/lunar/results/statistical_tests.json.

La comparación tiene cinco pares de semillas de entrenamiento y arroja evidencia insuficiente para establecer superioridad o equivalencia. Los desvíos de la primera tabla describen episodios. Los intervalos y las pruebas usan promedios por semilla de entrenamiento.

### Sesgo de Q por checkpoint

| Checkpoint | DQN | DDQN |
|---|---|---|
| 50 | +20.2 | +20.1 |
| 100 | +29.9 | +29.0 |
| 200 | −5.4 | −3.9 |
| 300 | −16.3 | −26.4 |
| 400 | −24.2 | −29.9 |
| 500 | −18.4 | −17.6 |
| 600 | −24.5 | −25.0 |

Fuente: docs/academic/tablas/tabla_lunar_sesgo_q.csv. En el checkpoint 0 ambos coinciden, +295.6, y corresponden a redes iniciales sin entrenar. Los valores de esta tabla corresponden a sondas con semillas 50 000 a 50 009. El sesgo final de la primera tabla usa las semillas 10 000 a 10 099.

### Desempeño por checkpoint, 20 episodios greedy

| Checkpoint | DQN recompensa | DQN éxito | DDQN recompensa | DDQN éxito |
|---|---|---|---|---|
| 0 | −643.0 | 0 % | −643.0 | 0 % |
| 50 | −167.9 | 0 % | −161.0 | 0 % |
| 100 | −100.6 | 0 % | −100.0 | 0 % |
| 200 | 172.5 | 54 % | 134.4 | 43 % |
| 300 | 216.5 | 62 % | 234.0 | 85 % |
| 400 | 252.8 | 92 % | 248.4 | 87 % |
| 500 | 238.7 | 83 % | 223.0 | 67 % |
| 600 | 240.1 | 76 % | 221.2 | 73 % |

Fuente: experiments/lunar/results/checkpoint_summary.csv.

### Hallazgos para la discusión

1. Curvas de aprendizaje prácticamente superpuestas.
2. Q − G observado positivo en los checkpoints 50 y 100 y negativo a partir del 200. El signo describe las trayectorias muestreadas.
3. La tasa de éxito durante los últimos 100 episodios de entrenamiento supera a la evaluación greedy del modelo final. Cambian las políticas, las semillas y los checkpoints utilizados. En evaluación, el tiempo agotado es frecuente.
4. El checkpoint 400 registró las medias más altas entre los puntos observados. La comparación es descriptiva y comparte semillas con la evaluación final.
5. La semilla 0 de DDQN concentra 43 de sus 52 choques.

## Reto 5 · PPO vs. (s, S)

### Diseño

- 3 escenarios de demanda × 3 semillas de PPO. Cada modelo completa 602 112 transiciones para un objetivo de 600 000.
- (s, S) ajustada por búsqueda exhaustiva en 100 escenarios, semillas 10 000 a 10 099.
- Evaluación en 200 escenarios, semillas 900 000 a 900 199, con demanda e inventario inicial idénticos para todas las políticas.
- check_env de Stable-Baselines3 y de Gymnasium superados.

### Parámetros (s, S) ajustados

| Escenario | s | S | Beneficio en calibración |
|---|---|---|---|
| Estable | 20 | 95 | 6 339.6 |
| Estacional | 20 | 110 | 6 217.6 |
| Alta | 30 | 110 | 10 386.2 |

Fuente: experiments/inventory/results/ss_tuned.json.

### Resultados de evaluación, media por episodio de 60 días

| Escenario | Política | Beneficio | Ingresos | Pedidos | Almacenamiento | Penalización | Inventario medio | Faltante |
|---|---|---|---|---|---|---|---|---|
| Estable | (s, S) | 6 306.2 | 14 326.8 | 564.8 | 512.2 | 11.2 | 42.7 | 2.8 |
| Estable | PPO | 6 205.5 | 14 320.5 | 588.7 | 583.8 | 13.3 | 48.7 | 3.3 |
| Estable | Aleatoria | 3 623.4 | 14 357.4 | 2 291.8 | 1 493.5 | 1.0 | 124.5 | 0.3 |
| Estacional | (s, S) | 6 189.4 | 14 126.3 | 488.6 | 594.3 | 30.8 | 49.5 | 7.7 |
| Estacional | PPO | 6 172.0 | 14 164.5 | 615.9 | 516.2 | 18.1 | 43.0 | 4.5 |
| Alta | (s, S) | 10 330.0 | 22 912.8 | 810.8 | 535.7 | 27.2 | 44.6 | 6.8 |
| Alta | PPO | 10 262.0 | 22 939.8 | 864.5 | 572.4 | 18.2 | 47.7 | 4.6 |

Fuente: experiments/inventory/results/summary_pooled.csv. El nivel de servicio es superior al 99 % en todos los casos evaluados en su propio escenario.

### Diferencia pareada PPO − (s, S)

| Comparación | Diferencia media | IC 95 % | PPO gana | p Wilcoxon |
|---|---|---|---|---|
| estable → estable | −100.7 | −107.2 a −94.3 | 2 / 200 | < 0.001 |
| estacional → estacional | −17.4 | −27.9 a −6.8 | 72 / 200 | < 0.001 |
| alta → alta | −68.0 | −77.5 a −58.4 | 32 / 200 | < 0.001 |
| estable → alta | −0.7 | −29.3 a 27.5 | 92 / 200 | 0.670 |
| estable → estacional | −57.8 | −68.4 a −46.7 | 36 / 200 | < 0.001 |

Fuente: experiments/inventory/results/statistical_tests.json. Por semilla, en el escenario estacional las semillas 1 y 2 tienen p = 0.055 y p = 0.090 en la t pareada.

PPO como porcentaje del beneficio de (s, S): estable 98.4 %, estacional 99.7 %, alta 99.3 %.

En los tres escenarios propios, el PPO histórico queda entre 0.3 % y 1.6 % por debajo de la regla calibrada en beneficio medio. Los intervalos y las pruebas están condicionados a los modelos entrenados y reflejan variación entre secuencias de demanda de 60 días. El trabajo compara con una regla estacionaria ajustada por rejilla. La optimalidad del MDP y la estructura interna de la política PPO quedan abiertas.

## Figuras disponibles

| N.º en el ensayo | Archivo | Contenido |
|---|---|---|
| 1 | figuras/fig01_curva_aprendizaje.png | Media móvil de recompensa |
| 2 | figuras/fig02_curvas_por_semilla.png | Curvas por semilla |
| 3 | figuras/fig05_resultados_episodios.png | Distribución de resultados |
| 4 | figuras/fig06_resultado_por_semilla.png | Recompensa por semilla |
| 5 | figuras/fig04_checkpoints.png | Desempeño por checkpoint |
| 6 | figuras/fig03_sesgo_q.png | Sesgo Q y retorno observado |
| 7 | figuras/fig07_perdida_q_duracion.png | Pérdida, Q y duración |
| 8 | figuras/fig09_entrenamiento_ppo.png | Entrenamiento PPO |
| 9 | figuras/fig10_beneficio_escenarios.png | Beneficio por escenario |
| 10 | figuras/fig11_diferencia_pareada.png | Diferencias pareadas |
| 11 | figuras/fig12_costos.png | Costos operativos |
| Anexo | figuras/fig08_epsilon.png, fig13_ajuste_ss.png, fig14_trayectoria_inventario.png | Complementarias |

Todas a 300 ppp. Se regeneran con `python scripts/make_academic_figures.py`.
