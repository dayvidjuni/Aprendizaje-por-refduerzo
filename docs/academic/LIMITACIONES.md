# Limitaciones experimentales

## Reto 3

1. **Tamaño de muestra.** Cinco pares de semillas. Las estimaciones tienen incertidumbre alta. Un cálculo de potencia futuro debe fijar una diferencia de interés y considerar la variabilidad de las diferencias pareadas.
2. **Una sola configuración de hiperparámetros.** Compartida por ambos algoritmos y no ajustada para ninguno. Otra configuración, por ejemplo actualización suave de la red objetivo o más episodios, podría cambiar el resultado.
3. **Presupuesto de 600 episodios.** Fijado para la comparación. Igualar episodios permite diferencias en las transiciones y las actualizaciones.
4. **Medición del sesgo.** Cada política greedy aporta sus propios estados visitados. En episodios truncados se excluyen los últimos 300 pasos del promedio pero se conservan sus recompensas para descontar el retorno. La contribución omitida se atenúa por un factor de hasta γ^300 ≈ 0.049. Su signo y magnitud dependen de la continuación. Los checkpoints 50 y 100 contienen muchos episodios truncados.
5. **Selección del modelo final.** Se usó el episodio 600 para la evaluación final. El episodio 400 tiene la mayor media descriptiva en 20 semillas por modelo. Esas semillas forman parte de las 100 de la evaluación final.
6. **Tiempo de entrenamiento.** Los 10 procesos corrieron simultáneamente en el mismo procesador. Los tiempos son comparables entre sí, pero no representan la velocidad de una ejecución aislada.
7. **Física fija.** No se evaluó viento ni turbulencia, opciones disponibles en LunarLander.

## Reto 5

1. **Reposición inmediata.** Con plazos de entrega, el estado debería incluir los pedidos en tránsito.
2. **Un solo producto y ventas perdidas.** No se modelan pedidos pendientes ni sustitución entre productos.
3. **Parámetros ilustrativos.** Precio, costos y capacidad no provienen de una empresa real.
4. **Ventaja informativa.** PPO observa el día de la semana; la política (s, S) estacionaria no lo usa. No se evaluó una (s, S) por día de la semana.
5. **Presupuesto y arquitectura fijos de PPO.** 602 112 transiciones por modelo, red 64 × 64. Se evaluaron tres modelos entrenados por escenario. Los intervalos cuantifican variabilidad entre demandas condicionada a esos modelos.
6. **Cuantización de pedidos.** Múltiplos de 5 para ambas políticas. La mejor regla de la rejilla es una línea base empírica. El estudio carece de un óptimo calculado para el MDP.
7. **Protocolo histórico de PPO.** Sus tres observaciones omitían el tiempo restante, el día 60 truncaba y las semillas del primer reset vectorizado se solapaban entre corridas. El entorno y el lanzador actuales corrigen estos puntos. La evaluación publicada conserva los modelos históricos.

## Aplicación

1. La interfaz no entrena modelos; solo reproduce episodios registrados y ejecuta inferencias con modelos ya entrenados.
2. Las partículas de los motores son decorativas, aunque se generan solo cuando la acción real del agente enciende el motor correspondiente.
3. En el repositorio se publican todos los checkpoints de la semilla 0 y solo el modelo final de las semillas 1 a 4, para limitar el tamaño.

## Documento de referencia

El sílabo de SIS311 menciona aprendizaje por refuerzo en las semanas 13 y 14. Los requisitos específicos se contrastaron con la solicitud de auditoría y la documentación del proyecto. La rúbrica y el enunciado original quedan pendientes de cotejo.
