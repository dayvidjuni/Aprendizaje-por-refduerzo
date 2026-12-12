# Guía para la exposición

## 1. El propósito en dos frases

Estudiamos si un programa puede aprender a decidir solo, por ensayo y error, en dos situaciones distintas: aterrizar una nave y reponer un almacén. Comparamos con cuidado algoritmos de aprendizaje por refuerzo entre sí y contra una regla clásica, y medimos qué ocurre de verdad, aunque el resultado no sea el que esperaba la teoría.

## 2. Cómo funcionan los algoritmos, con palabras sencillas

**DQN.** Una red neuronal recibe la situación de la nave, ocho números, y devuelve una nota para cada una de las cuatro acciones posibles. La nave hace la acción con mejor nota. Al principio las notas son malas; la red las corrige comparándolas con lo que realmente pasó: recompensa recibida más la mejor nota del siguiente momento. Dos trucos la estabilizan:
- Memoria de repetición: guarda 100 000 experiencias y aprende de muestras al azar, no solo de lo último.
- Red objetivo: una copia congelada de la red calcula el objetivo y se actualiza cada 1 000 pasos, para que el blanco no se mueva en cada intento.

**Exploración ε-greedy.** Al principio la nave actúa al azar casi siempre, ε = 1, y poco a poco confía en lo aprendido, hasta ε = 0.01.

**Double DQN.** Igual que DQN, salvo un detalle: para el objetivo, la red principal elige la mejor acción del siguiente momento y la red objetivo dice cuánto vale. Así un error optimista de una red no se propaga automáticamente.

**PPO.** El agente del almacén tiene un actor, que propone cuánto pedir con ciertas probabilidades, y un crítico, que estima cuánto vale cada situación. Si una decisión resultó mejor de lo esperado, el actor la hace más probable, pero con un límite del 20 % por actualización para no cambiar bruscamente.

**Política (s, S).** Regla de toda la vida: si el inventario baja a s o menos, pide hasta llegar a S. Con nuestros datos: s = 20 y S = 95 en el escenario estable.

## 3. La diferencia matemática entre DQN y Double DQN

DQN: y = r + γ (1 − d) · max_a' Q_objetivo(s', a')

Double DQN: y = r + γ (1 − d) · Q_objetivo(s', argmax_a' Q_política(s', a'))

Idea clave: el máximo de varias estimaciones con ruido es, en promedio, mayor que el verdadero máximo. Double DQN separa quién elige y quién evalúa. Su objetivo nunca es mayor que el de DQN. En la aplicación, Fundamentos, sección 07, hay una calculadora y un experimento con ruido que lo muestran.

d vale 1 solo si el episodio terminó de verdad, por choque o reposo. Si se cortó por tiempo, d = 0, porque la nave seguiría existiendo.

## 4. Los dos MDP

| | LunarLander | Almacén |
|---|---|---|
| Estado | posición x, y; velocidades; ángulo; giro; contacto de cada pata | inventario / 150; día de la semana como seno y coseno |
| Acciones | nada, lateral izquierdo, principal, lateral derecho | pedir 0, 5, …, 100 |
| Transición | física Box2D | llega el pedido, demanda Poisson, se vende lo posible |
| Recompensa | acercarse despacio y recto, +100 reposo, −100 choque, costo de combustible | ventas − compras − costo fijo − almacenamiento − faltantes |
| Fin | choque, reposo, salida o 1 000 pasos | 60 días |
| γ | 0.99 | 0.99 |

## 5. Cómo leer las gráficas

- **Curva de aprendizaje:** media móvil de 100 episodios. Ambas curvas casi se superponen y cruzan 200 hacia el episodio 270.
- **Sesgo de Q:** encima de cero significa que la red es optimista, debajo, pesimista. Ambas redes fueron optimistas al inicio y pesimistas al final, igual una que otra.
- **Resultados por episodio:** DQN falla sobre todo por quedarse flotando; Double DQN choca más, pero casi todo en una semilla.
- **Checkpoints:** el mejor momento fue el episodio 400, no el 600.
- **PPO vs. (s, S):** barras casi iguales; la diferencia es de 0.3 % a 1.6 % del beneficio.
- **Diferencia pareada:** histograma de PPO menos (s, S) en los mismos 200 escenarios; casi todo cae un poco a la izquierda de cero.

## 6. Decisiones de arquitectura

- La física y la economía se calculan solo en Python. La web únicamente dibuja lo que el backend le envía, para no tener dos versiones de la ciencia que puedan diferir.
- FastAPI expone tres tipos de ejecución claramente separados: episodio registrado, inferencia nueva con el modelo real y entrenamiento, que solo se hace por scripts.
- Mismo código para DQN y Double DQN, una sola función cambia. Así cualquier diferencia se debe al algoritmo y no a la implementación.
- Entrenamiento en CPU, un proceso por semilla: con redes pequeñas es más rápido que la GPU y permitió 10 corridas en paralelo.
- Estado completo guardado cada 25 episodios y prueba automática que demuestra que reanudar da exactamente el mismo resultado.

## 7. Preguntas difíciles y respuestas

**¿Por qué Double DQN no fue mejor si el artículo dice que sí?**
El artículo usa juegos de Atari con 18 acciones y 50 millones de pasos. Nosotros, 4 acciones y unos 230 000 pasos. Medimos la sobreestimación directamente contra el retorno real y solo apareció al inicio; después ambas redes subestimaron. Si no hay sobreestimación que corregir, Double DQN no tiene ventaja que mostrar. Nuestro resultado matiza el alcance del artículo, no lo contradice.

**¿Cinco semillas no son pocas?**
Sí, y lo decimos. Por eso no afirmamos que uno sea mejor. Con el efecto observado, d = −0.26, harían falta cientos de semillas para detectarlo. Lo honesto es decir que no hay evidencia de diferencia.

**¿Por qué el éxito en evaluación, 75 %, es menor que en entrenamiento, más de 90 %?**
En evaluación quitamos toda la exploración. Sin un mínimo de azar, la política queda a veces atrapada flotando. Es un hallazgo, no un error, y muestra por qué hay que reportar cómo se evaluó.

**¿Cómo saben que la comparación es justa?**
Mismos pesos iniciales, mismas condiciones iniciales por episodio, mismos hiperparámetros y mismas semillas de evaluación. En el checkpoint 0 ambos dan exactamente −643.0, lo que confirma que parten del mismo punto.

**¿Cómo distinguen terminado de truncado?**
Gymnasium devuelve dos señales. Solo terminated se guarda como fin; un truncamiento por tiempo conserva el valor futuro. Está en agent.py, función step, y lo verifica una prueba.

**¿Por qué PPO pierde contra una regla tan simple?**
Porque en este modelo esa regla es casi la óptima, lo demostró Scarf en 1960. La pregunta interesante es cuánto se acerca PPO sin saber teoría de inventarios: llega al 98.4 a 99.7 % y descubre por sí solo una regla del mismo tipo. Pierde por guardar unas 6 unidades más de inventario.

**¿No le dieron ventaja a (s, S) al ajustarla?**
Se ajustó con 100 escenarios de calibración distintos de los de evaluación, igual que PPO se entrenó con escenarios propios. Ninguna política vio los escenarios de evaluación.

**¿Y PPO no tiene ventaja por ver el día de la semana?**
Sí, tiene más información, y lo reportamos. Aun así no logró superar a (s, S) en el escenario estacional, aunque fue donde quedó más cerca.

**¿Las animaciones son reales?**
La posición, el ángulo, las patas, la acción y el resultado vienen del entorno real. Las partículas del motor son decorativas, pero solo aparecen cuando la acción real enciende ese motor. En el almacén cada número y cada caja provienen de la simulación del backend.

**¿Por qué reposición inmediata?**
Es una simplificación pedida por el reto para no complicar el modelo. Está documentada como limitación; con plazo de entrega habría que añadir los pedidos en tránsito al estado.

**¿Qué harían con más tiempo?**
Más semillas, entornos con más acciones, selección del mejor modelo por validación, plazos de entrega en el inventario y una (s, S) por día de la semana.

## 8. Guion de demostración, 10 minutos

| Tiempo | Pantalla | Qué decir |
|---|---|---|
| 0:00–1:00 | Inicio | Propósito, dos retos, todo proviene de experimentos reales |
| 1:00–2:30 | Fundamentos, secciones 01 y 07 | Ciclo agente entorno; calculadora DQN vs. Double DQN y experimento de ruido |
| 2:30–4:00 | LunarLander, Evolución | Checkpoint 0: se estrella. 50: flota. 200: a veces aterriza. 600: aterriza. Misma semilla 10000 |
| 4:00–5:00 | LunarLander, Comparación | Misma condición inicial para ambos; ejecutar inferencia nueva con otra semilla |
| 5:00–5:30 | Agente aleatorio | Línea base: −173 de media, 92 % choques |
| 5:30–6:45 | Resultados, Reto 3 | Tabla 1, curva, sesgo Q; mensaje: no hay diferencia significativa |
| 6:45–8:30 | Inventarios, PPO vs. (s, S) | Iniciar a 2×, mostrar camión, ventas, faltantes y el desglose de la recompensa |
| 8:30–9:30 | Resultados, Reto 5 | Diferencias pareadas: PPO 98.4–99.7 % de (s, S), por qué |
| 9:30–10:00 | Conclusión | Ninguna variante de DQN se impone; PPO se acerca a lo óptimo sin conocer la teoría |

Antes de exponer: abrir la aplicación con `scripts\iniciar.ps1`, dejar cargadas las pestañas en el navegador y comprobar que el backend responde.

## 9. Fragmentos de código que hay que entender

**Objetivo DQN vs. Double DQN**, backend/rl_lab/lunar/agent.py:

```python
def td_target(policy_net, target_net, rewards, next_obs, terminated, gamma, double):
    with torch.no_grad():
        next_q_target = target_net(next_obs)
        if double:
            best_actions = policy_net(next_obs).argmax(dim=1, keepdim=True)
            next_values = next_q_target.gather(1, best_actions).squeeze(1)
        else:
            next_values = next_q_target.max(dim=1).values
        return rewards + gamma * (1.0 - terminated) * next_values
```

**Paso de aprendizaje**, mismo archivo: muestrea un lote, calcula Q de las acciones tomadas, compara con el objetivo con pérdida de Huber y actualiza. Cada 1 000 pasos copia la red de política en la red objetivo.

**Solo terminated corta el futuro**, backend/rl_lab/lunar/train.py:

```python
next_obs, reward, terminated, truncated, _ = env.step(action)
out_learn = agent.step(obs, action, reward, next_obs, terminated)
```

**Economía de un día**, backend/rl_lab/inventory/env.py, función day_economics: recibido limitado por capacidad, ventas, faltantes, costos y beneficio.

**Política (s, S)**, backend/rl_lab/inventory/policies.py:

```python
if env.inventory <= self.s:
    return env.qty_to_action(self.S - env.inventory)
return 0
```

**Misma demanda para ambas políticas:** la demanda de los 60 días se genera al reiniciar el entorno con la semilla, antes de cualquier acción.
