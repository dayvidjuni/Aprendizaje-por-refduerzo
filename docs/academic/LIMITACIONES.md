# Limitaciones experimentales

## Reto 3

1. **Tamaño de muestra.** Cinco semillas por algoritmo. La potencia estadística solo permite detectar diferencias grandes; con d = −0.26 harían falta del orden de 200 semillas por grupo para detectarla con potencia de 80 %.
2. **Una sola configuración de hiperparámetros.** Compartida por ambos algoritmos y no ajustada para ninguno. Otra configuración, por ejemplo actualización suave de la red objetivo o más episodios, podría cambiar el resultado.
3. **Presupuesto de 600 episodios.** Exigido por el reto. Es pequeño frente a los millones de pasos de los estudios de referencia, y puede no bastar para que aparezcan diferencias de largo plazo.
4. **Medición del sesgo.** Se calcula en estados visitados por la política greedy y en 10 episodios por checkpoint. Los episodios truncados excluyen sus últimos 300 pasos, por lo que su retorno observado queda subestimado como mucho en γ^300 ≈ 0.05 veces el valor de cola.
5. **Selección del modelo final.** Se usó el episodio 600 por exigencia del protocolo, aunque el episodio 400 fue mejor. No se aplicó selección por validación.
6. **Tiempo de entrenamiento.** Los 10 procesos corrieron simultáneamente en el mismo procesador. Los tiempos son comparables entre sí, pero no representan la velocidad de una ejecución aislada.
7. **Física fija.** No se evaluó viento ni turbulencia, opciones disponibles en LunarLander.

## Reto 5

1. **Reposición inmediata.** No hay plazo de entrega. Con plazo, el estado debería incluir los pedidos en camino y (s, S) dejaría de ser tan cercana a lo óptimo.
2. **Un solo producto y ventas perdidas.** No se modelan pedidos pendientes ni sustitución entre productos.
3. **Parámetros ilustrativos.** Precio, costos y capacidad no provienen de una empresa real.
4. **Ventaja informativa.** PPO observa el día de la semana; la política (s, S) estacionaria no lo usa. No se evaluó una (s, S) por día de la semana.
5. **Presupuesto y arquitectura fijos de PPO.** 600 000 pasos, red 64 × 64. No se exploraron otras configuraciones ni formas de recompensa.
6. **Cuantización de pedidos.** Múltiplos de 5 para ambas políticas, lo que limita levemente a ambas por igual.

## Aplicación

1. La interfaz no entrena modelos; solo reproduce episodios registrados y ejecuta inferencias con modelos ya entrenados.
2. Las partículas de los motores son decorativas, aunque se generan solo cuando la acción real del agente enciende el motor correspondiente.
3. En el repositorio se publican todos los checkpoints de la semilla 0 y solo el modelo final de las semillas 1 a 4, para limitar el tamaño.

## Documento de referencia

El PDF del docente con los retos no se encontró en el equipo durante la ejecución. Los requisitos se tomaron de la especificación del proyecto, que reproduce los criterios de los retos 3 y 5. Conviene contrastar el ensayo con el PDF original antes de la entrega.
