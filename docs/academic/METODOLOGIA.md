# Metodología experimental

## Enfoque

Estudio experimental cuantitativo con comparación controlada. Para cada reto se fijan las condiciones del entorno, los presupuestos de entrenamiento y las semillas, y solo se varía el algoritmo o la política bajo estudio.

## Reto 3

### Variables

- Independiente: algoritmo, DQN o Double DQN.
- Dependientes: recompensa por episodio, tasa de éxito, tipo de final del episodio, duración, valores Q predichos, sesgo Q frente al retorno observado, pérdida, tiempo de entrenamiento y estabilidad.
- Controladas: arquitectura, hiperparámetros, 600 episodios, inicialización de la red, secuencia de condiciones iniciales, calendario de ε, semillas de evaluación.

### Procedimiento

1. Implementación propia en PyTorch, archivo backend/rl_lab/lunar/agent.py. Ambos algoritmos usan la misma clase y difieren solo en la función td_target.
2. Entrenamiento de 10 corridas en paralelo, un hilo de CPU por proceso: `python scripts/run_lunar_all.py`.
3. En cada episodio se registra: recompensa, duración, ε, pérdida media, Q máximo medio, Q del estado inicial, Q y objetivo medios del lote, tipo de final y tiempo.
4. Checkpoints en los episodios 0, 50, 100, 200, 300, 400, 500 y 600, con 10 episodios de sondeo greedy para medir el sesgo Q.
5. Estado completo guardado cada 25 episodios: redes, optimizador, memoria de repetición y generadores aleatorios. La prueba test_training_resume_matches_uninterrupted verifica que reanudar produce exactamente los mismos resultados.
6. Evaluación desde backend. `python -m rl_lab.lunar.evaluate --skip-checkpoints` reevalúa los finales y conserva los resultados intermedios publicados. El comando sin esa opción requiere todos los checkpoints locales.

### Clasificación de finales

- aterrizaje: la nave queda en reposo, recompensa terminal +100.
- choque: el cuerpo de la nave toca el suelo.
- fuera_de_limites: |x| ≥ 1.
- tiempo_agotado: truncado a los 1 000 pasos.
- en plataforma: aterrizaje con |x| ≤ 0.2.

### Tratamiento de terminación y truncamiento

Gymnasium separa terminated y truncated. Solo terminated se guarda en la memoria como fin del episodio, y por tanto anula el término futuro del objetivo. Un truncamiento conserva el valor del estado siguiente.

### Análisis estadístico

La unidad de análisis es la semilla de entrenamiento. Cada media resume 100 episodios del mismo modelo. Las condiciones se emparejan por semilla de entrenamiento y de evaluación. Se reportan t pareada y Wilcoxon para el retorno, junto con Welch, Mann-Whitney, d de Cohen e intervalos bootstrap descriptivos. Con cinco pares, la inferencia es exploratoria. El diagnóstico Q − G promedia primero dentro de cada trayectoria y luego entre trayectorias.

## Reto 5

### Modelo

Ver FORMULAS.md, sección dinámica diaria. Supuestos explícitos:

- Reposición inmediata: el pedido llega antes de la demanda del mismo día. Simplificación documentada.
- Ventas perdidas: la demanda no atendida no se acumula.
- Capacidad de 150 unidades: lo que no cabe no se recibe ni se paga.
- Valor residual al costo para el inventario final del día 60.
- Inventario inicial uniforme entre 20 y 60.

El estado del MDP de horizonte finito incluye el inventario y el día del episodio. La observación actual codifica inventario normalizado, seno y coseno del día de la semana, y la fracción de tiempo restante. El entorno actual devuelve `terminated=True` al liquidar el inventario del día 60. Los modelos históricos recibían las primeras tres entradas y se entrenaron con truncamiento al día 60. SB3 podía continuar el cálculo de valor desde la observación final. Se conserva su inferencia con las tres entradas que esperan.

### Variables

- Independiente: política, PPO o (s, S), y escenario de demanda.
- Dependientes: beneficio total y promedio diario, ingresos, costos de adquisición, pedidos y almacenamiento, penalizaciones, nivel de servicio, inventario promedio, demanda insatisfecha y número de pedidos.

### Separación de semillas

| Uso | Semillas |
|---|---|
| Entrenamiento PPO histórico | SB3 aplicó semilla + rango al primer reset vectorizado, con solapamiento entre corridas |
| Entrenamiento PPO actual | semilla × 1000 + rango, aplicada después de construir PPO |
| Ajuste de (s, S) | 10 000 a 10 099 |
| Evaluación final | 900 000 a 900 199 |

### Justicia de la comparación

- Mismo espacio de acciones para ambas políticas.
- Misma secuencia de demanda e inventario inicial por semilla, generados al reiniciar el entorno y sin depender de las acciones. Lo verifica la prueba test_demand_independent_of_policy.
- PPO determinista en evaluación.
- La escala ×0.01 de la recompensa se usa solo durante el entrenamiento de PPO y no altera el orden de preferencia entre políticas.
- PPO usa el día de la semana. La regla (s, S) estacionaria usa únicamente el inventario. Redondea el pedido a un múltiplo de cinco, limitado a 100 unidades antes de aplicar la capacidad.

### Análisis estadístico

En la comparación agregada se promedia el beneficio de las tres políticas PPO para cada semilla de demanda y se resta el beneficio de (s, S). El bootstrap, la t pareada, Wilcoxon y el conteo de victorias usan los 200 pares y condicionan explícitamente a esas políticas entrenadas. El beneficio reportado suma los importes diarios sin descuento. PPO optimiza recompensa descontada con γ = 0.99.

## Reproducción completa

```
python scripts/verify_experiments.py
python scripts/make_academic_figures.py
```
