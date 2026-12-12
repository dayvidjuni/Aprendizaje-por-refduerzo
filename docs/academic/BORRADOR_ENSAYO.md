# Evaluación experimental de algoritmos de aprendizaje por refuerzo profundo aplicados al control autónomo y la gestión dinámica de inventarios

Universidad Nacional del Altiplano, Puno
Facultad de Ingeniería Mecánica Eléctrica, Electrónica y Sistemas
Escuela Profesional de Ingeniería de Sistemas

Curso: Inteligencia Artificial, semestre 2026-II
Docente: Ing. Sosa Maydana Carlos Boris
Estudiante: [completar nombre y código]
Fecha: diciembre de 2026

---

## 1. Resumen

El ensayo compara DQN y Double DQN en el descenso de un módulo lunar simulado y PPO frente a una regla (s, S) en un almacén con demanda Poisson. Los agentes lunares se entrenaron durante 600 episodios para cada una de cinco semillas emparejadas. Se evaluaron de forma greedy en 100 condiciones iniciales comunes. DQN obtuvo un retorno medio de 237.1 y Double DQN de 226.9. La diferencia fue inconcluyente. En las sondas, la diferencia entre Q y el retorno descontado observado fue positiva en los checkpoints 50 y 100 y negativa desde el 200. El diagnóstico depende de los estados visitados y de los retornos observables. En inventarios, el PPO histórico alcanzó entre el 98.4 % y el 99.7 % del beneficio de la regla ajustada en los tres escenarios propios, con niveles de servicio superiores al 99 %. Los intervalos de inventario se refieren a la demanda simulada para las políticas entrenadas.

## 2. Abstract

This study compares DQN and Double DQN on a simulated lunar landing task and PPO against a tuned (s, S) rule in a warehouse with Poisson demand. The lunar agents trained for 600 episodes for each of five matched training seeds and were evaluated greedily on 100 shared initial conditions. Mean returns were 237.1 for DQN and 226.9 for Double DQN, with inconclusive evidence of a difference. The gap between predicted Q and observed discounted return was positive at checkpoints 50 and 100 and negative from checkpoint 200 in the probe episodes. This diagnostic depends on visited states and observable returns. The historical PPO policies achieved 98.4% to 99.7% of the tuned rule’s profit in the three matched inventory scenarios, with service levels above 99%. The inventory intervals describe demand variation conditional on the trained policies.

## 3. Palabras clave

Aprendizaje por refuerzo profundo; DQN; Double DQN; sobreestimación de valores Q; PPO; gestión de inventarios; política (s, S).

Keywords: deep reinforcement learning; DQN; Double DQN; Q-value overestimation; PPO; inventory management; (s, S) policy.

## 4. Introducción

Muchas decisiones importantes no se toman una sola vez, sino de forma repetida y encadenada. Un piloto corrige la trayectoria segundo a segundo, y el encargado de un almacén decide cada mañana cuánto pedir sin saber cuántos clientes llegarán. En ambos casos una buena decisión hoy depende de lo que pueda pasar mañana. El aprendizaje por refuerzo estudia precisamente cómo un agente puede aprender este tipo de conducta por ensayo y error, guiado solo por una señal de recompensa (Sutton & Barto, 2018).

En la última década, la combinación del aprendizaje por refuerzo con redes neuronales dio lugar al aprendizaje por refuerzo profundo. El trabajo de Mnih et al. (2015) mostró que un mismo algoritmo, la Deep Q-Network o DQN, podía aprender a jugar decenas de videojuegos a partir de la imagen de la pantalla. Poco después, van Hasselt et al. (2016) observaron que DQN tiende a sobreestimar el valor de sus acciones y propusieron Double DQN, una modificación pequeña que separa la elección de la acción de su evaluación. Por otra parte, los métodos de gradiente de política como PPO (Schulman et al., 2017) se han convertido en una opción habitual para problemas de decisión en logística y operaciones.

Sin embargo, las mejoras reportadas en la literatura suelen obtenerse con grandes presupuestos de cómputo y en problemas concretos. Henderson et al. (2018) advirtieron que los resultados del aprendizaje por refuerzo profundo varían mucho entre semillas y configuraciones, y que es fácil sacar conclusiones apresuradas. Por eso tiene valor repetir los experimentos en condiciones controladas, con un presupuesto modesto, y preguntarse qué se observa realmente.

Este ensayo aborda dos retos planteados en el curso de Inteligencia Artificial. El reto 3 compara DQN y Double DQN en el entorno LunarLander-v3, donde un módulo debe posarse sobre una plataforma lunar. El reto 5 construye un entorno de inventario con demanda de Poisson y compara un agente PPO con la política tradicional (s, S). Como apoyo se desarrolló Reinforcement Lab, una aplicación interactiva que permite observar los agentes entrenados, pero el objeto de estudio son los experimentos y sus resultados.

### 4.1. Pregunta de investigación

¿En qué medida los algoritmos de aprendizaje por refuerzo profundo DQN, Double DQN y PPO logran desempeños competitivos en un problema de control autónomo y en un problema de gestión de inventarios, y reduce Double DQN de forma medible la sobreestimación de valores Q frente a DQN cuando ambos se entrenan bajo el mismo presupuesto de 600 episodios?

### 4.2. Objetivo general

Evaluar experimentalmente el desempeño de DQN, Double DQN y PPO en el control autónomo de un módulo lunar y en la gestión dinámica de inventarios, mediante comparaciones justas y reproducibles con líneas base adecuadas.

### 4.3. Objetivos específicos

1. Implementar DQN y Double DQN desde cero, con memoria de repetición, red objetivo y exploración ε-greedy, y entrenarlos en LunarLander-v3 durante 600 episodios con varias semillas.
2. Medir la recompensa, la tasa de aterrizajes exitosos, la estabilidad y la diferencia entre los valores Q predichos y los retornos realmente observados.
3. Formular como proceso de decisión de Markov un problema de inventario con demanda de Poisson e implementarlo como entorno de Gymnasium.
4. Entrenar un agente PPO y compararlo con una política (s, S) ajustada en escenarios independientes, usando las mismas secuencias de demanda.
5. Interpretar los resultados con pruebas estadísticas y señalar las limitaciones del estudio.

## 5. Estado del arte

### 5.1. Aprendizaje por refuerzo y procesos de decisión de Markov

El marco formal del aprendizaje por refuerzo es el proceso de decisión de Markov, que describe un problema mediante estados, acciones, probabilidades de transición, recompensas y un factor de descuento (Puterman, 1994). En cada paso el agente observa el estado, elige una acción, recibe una recompensa y pasa a un nuevo estado. Su meta es maximizar la suma descontada de recompensas futuras, llamada retorno. La idea central para resolverlo procede de Bellman (1957): el valor de una situación puede escribirse como la recompensa inmediata más el valor descontado de la situación siguiente.

### 5.2. De Q-Learning a DQN

Q-Learning (Watkins & Dayan, 1992) aprende una función Q que estima cuánto vale tomar cada acción en cada estado, y la corrige paso a paso hacia el objetivo de Bellman. Cuando los estados son continuos, como la posición y la velocidad de una nave, no es posible guardar una tabla y se recurre a una función aproximada. DQN usa una red neuronal para ese fin y añade dos mecanismos que estabilizan el aprendizaje: la memoria de repetición de experiencias, introducida por Lin (1992), y una red objetivo que se actualiza con menos frecuencia (Mnih et al., 2015).

### 5.3. El problema de la sobreestimación

Thrun y Schwartz (1993) mostraron que, cuando los valores Q contienen errores, tomar el máximo entre ellos produce en promedio un valor demasiado alto. Van Hasselt (2010) propuso Double Q-Learning para corregirlo, usando dos estimadores: uno elige la acción y el otro la evalúa. Van Hasselt et al. (2016) trasladaron esta idea a DQN aprovechando que ya existen dos redes, la de política y la objetivo, y reportaron menos sobreestimación y mejores puntuaciones en muchos juegos de Atari. La comparación que se presenta aquí examina si ese beneficio aparece en un problema de control más pequeño y con un presupuesto de entrenamiento reducido.

### 5.4. Métodos actor-crítico y PPO

Los métodos actor-crítico combinan una política, el actor, con una estimación del valor, el crítico (Konda & Tsitsiklis, 2000). PPO, propuesto por Schulman et al. (2017), mejora la política mediante pasos pequeños: recorta la función objetivo para que la nueva política no se aleje demasiado de la anterior. Para estimar la ventaja de cada acción suele emplearse la técnica GAE (Schulman et al., 2016). PPO es estable, fácil de ajustar y está disponible en bibliotecas como Stable-Baselines3 (Raffin et al., 2021).

### 5.5. Aprendizaje por refuerzo en gestión de inventarios

La teoría clásica de inventarios demostró la optimalidad de políticas (s, S) bajo determinadas hipótesis de costos y transiciones (Scarf, 1960). La regla ordena hasta el nivel S cuando el inventario cae a s o menos. Boute et al. (2022) revisaron aplicaciones de aprendizaje por refuerzo en inventarios. Gijsbrechts et al. (2022) compararon políticas aprendidas con heurísticas en varios problemas. En este trabajo (s, S) es una línea base empírica calibrada para cada escenario.

### 5.6. Rigor en la evaluación

Henderson et al. (2018) y Agarwal et al. (2021) recomiendan reportar varias semillas, mostrar la variabilidad, separar el entrenamiento de la evaluación y evitar conclusiones basadas en pocas ejecuciones. Estas recomendaciones guiaron el diseño experimental de este trabajo.

## 6. Materiales y métodos

### 6.1. Herramientas

Los experimentos se programaron en Python 3.11 con PyTorch 2.15 (Paszke et al., 2019), Gymnasium 1.4 (Towers et al., 2024), Stable-Baselines3 2.9, NumPy, Pandas y SciPy. Se usó una computadora con procesador Intel Core i5-12450H de 12 hilos y 24 GB de memoria. Las redes de DQN son pequeñas, por lo que se entrenaron en el procesador, un proceso por semilla, lo que resultó más rápido que usar la tarjeta gráfica disponible.

### 6.2. Reto 3: el entorno LunarLander-v3

El estado está formado por ocho números: posición horizontal y vertical, velocidad horizontal y vertical, ángulo, velocidad angular y dos indicadores que señalan si cada pata toca el suelo. El agente puede elegir entre cuatro acciones: no hacer nada, encender el propulsor lateral que empuja hacia la izquierda, encender el motor principal o encender el lateral que empuja hacia la derecha. La recompensa premia acercarse a la plataforma despacio y en posición horizontal, suma 10 puntos por cada pata apoyada, otorga 100 puntos al quedar en reposo y resta 100 al chocar; además castiga el consumo de combustible. Un episodio con 200 puntos o más se considera exitoso.

Un episodio puede terminar de dos maneras que conviene distinguir. Termina de verdad cuando la nave choca, sale del área o se detiene; en ese caso no hay futuro que valorar. Se trunca cuando alcanza el límite de 1 000 pasos; aquí la situación sí tendría futuro y el algoritmo debe seguir considerándolo.

### 6.3. Algoritmos DQN y Double DQN

Ambos algoritmos comparten el mismo código y difieren solo en el cálculo del objetivo que la red intenta alcanzar. DQN toma el mayor valor que la red objetivo asigna a las acciones del estado siguiente:

y = r + γ (1 − d) · max Q_objetivo(s′, a′)

Double DQN deja que la red de política elija la mejor acción y pide a la red objetivo que la evalúe:

y = r + γ (1 − d) · Q_objetivo(s′, argmax Q_política(s′, a′))

En ambas fórmulas, d vale 1 solo cuando el episodio terminó de verdad, y vale 0 cuando fue truncado por tiempo.

La red recibe los ocho números del estado, tiene dos capas ocultas de 256 neuronas y devuelve un valor por acción. Los hiperparámetros, idénticos para ambos algoritmos, se resumen en la Tabla 1. Se eligieron valores habituales para entornos de control de este tamaño, sin ajuste específico para ninguno de los dos algoritmos, para que la comparación no favoreciera a uno de ellos.

**Tabla 1.** Hiperparámetros de DQN y Double DQN.

| Parámetro | Valor | Justificación |
|---|---|---|
| Episodios de entrenamiento | 600 | Exigido por el reto |
| Red neuronal | 8, 256, 256, 4, activación ReLU | Suficiente para un estado de 8 variables |
| Optimizador | Adam, tasa 0.0005 | Valor usual en DQN para control |
| Factor de descuento γ | 0.99 | Horizonte de unos 100 pasos |
| Memoria de repetición | 100 000 transiciones | Varios cientos de episodios recientes |
| Tamaño de lote | 128 | Equilibrio entre ruido y costo |
| Pasos iniciales antes de aprender | 1 000 | Llenar la memoria durante la exploración inicial |
| Frecuencia de aprendizaje | cada 4 pasos | Práctica estándar |
| Copia a la red objetivo | cada 1 000 pasos | Objetivo estable entre copias |
| Exploración ε | de 1.0 a 0.01, factor 0.99 por episodio | Exploración casi nula desde el episodio 460 |
| Función de pérdida | Huber, gradiente recortado a 10 | Robusta frente a errores grandes |

### 6.4. Protocolo experimental del reto 3

Cada algoritmo se entrenó cinco veces, con las semillas 0 a 4. Para una misma semilla, DQN y Double DQN partieron de los mismos pesos iniciales y enfrentaron las mismas condiciones iniciales en cada episodio, porque el entorno se reinició con la semilla de entrenamiento multiplicada por 100 000 más el número de episodio. Se guardaron copias de la red en los episodios 0, 50, 100, 200, 300, 400, 500 y 600, y el estado completo del entrenamiento cada 25 episodios para poder reanudarlo si se interrumpía.

En cada checkpoint se ejecutaron 10 episodios greedy por semilla de entrenamiento. Se contrastó Q de la acción elegida con su retorno descontado observado en los mismos pasos. La diferencia Q − G se promedió primero por episodio. Cuando hubo truncamiento se excluyeron del promedio los últimos 300 pasos y se descontaron las recompensas hasta el corte. Un valor positivo indica que Q excede ese retorno observado en las trayectorias muestreadas. Cada política recorre sus propios estados y el retorno truncado omite una cola de signo desconocido, lo que limita la interpretación como sesgo de maximización.

La evaluación final usó el modelo del episodio 600 de cada semilla, sin exploración, en 100 episodios con las semillas 10 000 a 10 099, iguales para ambos algoritmos. Como referencia se evaluó también un agente que elige acciones al azar. Para la comparación estadística se tomó como unidad la media de cada semilla de entrenamiento, con cinco valores por algoritmo, y se aplicaron la prueba t de Welch, la prueba de Mann-Whitney y el tamaño del efecto d de Cohen.

### 6.5. Reto 5: el entorno de inventario

Se construyó un entorno propio que hereda de la clase Env de Gymnasium y que fue validado con la función check_env. La Tabla 2 resume el proceso de decisión de Markov.

**Tabla 2.** Definición del problema de inventario.

| Elemento | Definición |
|---|---|
| Estado del MDP | Inventario disponible y día del episodio. El entorno actual observa inventario normalizado, seno y coseno del día de la semana y fracción de tiempo restante |
| Acción | Cantidad a pedir: 0, 5, 10, … hasta 100 unidades, 21 opciones |
| Transición | Llega el pedido, se presenta una demanda de Poisson con media según el día, se vende lo posible |
| Recompensa | Beneficio neto del día |
| Horizonte | 60 días, factor de descuento 0.99 |

Cada día sigue siempre el mismo orden. Primero el agente observa el inventario y decide cuánto pedir. El pedido llega de inmediato, antes de abrir la tienda; esta reposición inmediata es una simplificación deliberada. Si el pedido no cabe en el almacén de 150 unidades, solo se recibe y se paga lo que cabe. Luego llega la demanda y se vende lo que alcance. La demanda que no se atiende se pierde y se penaliza; no se acumula para el día siguiente. Al cierre se cobra el almacenamiento de lo que queda.

La recompensa diaria es:

beneficio = 12 · vendido − 6 · recibido − 40 · [se recibió un pedido] − 0.2 · inventario final − 4 · demanda no atendida + 6 · inventario final · [día 60]

Los parámetros económicos se expresan en unidades monetarias ilustrativas. El inventario inicial se sortea entre 20 y 60 unidades y el saldo del último día tiene valor residual al costo de compra. El entorno actual termina al cierre del día 60.

Se definieron tres escenarios de demanda: estable, con media de 20 unidades diarias; estacional, con medias de 14, 16, 18, 20, 26, 30 y 16 de lunes a domingo; y alta, con media de 32 unidades.

### 6.6. Políticas comparadas y protocolo del reto 5

La política (s, S) busca llegar a S cuando el inventario cae a s o menos. Redondea a un múltiplo de cinco y limita la orden a 100 unidades, antes de la restricción de capacidad. Se ajustó por búsqueda en rejilla sobre 100 escenarios de calibración con las semillas 10 000 a 10 099. Se eligieron (20, 95), (20, 110) y (30, 110) para demanda estable, estacional y alta.

Se entrenaron tres modelos PPO por escenario con Stable-Baselines3. Se solicitaron 600 000 transiciones y cada modelo completó 602 112 por el tamaño del rollout, con 10 032 episodios completos. Se usaron dos capas de 64 neuronas, 8 entornos vectorizados, tasa 0.0003, recorte 0.2 y entropía 0.01. La recompensa se escaló por 0.01 durante el entrenamiento. Los modelos históricos observaron inventario y día semanal, con truncamiento al día 60 y semillas de primer reset vectorizado solapadas entre corridas. El entorno y el lanzador actuales corrigen esos dos aspectos del horizonte y separan las semillas de vectorización, mientras que la evaluación mantiene los pesos históricos.

La evaluación usó 200 escenarios con las semillas 900 000 a 900 199, que no se emplearon ni para entrenar a PPO ni para ajustar (s, S). Para cada semilla ambas políticas enfrentaron exactamente la misma secuencia de demanda y el mismo inventario inicial, y PPO actuó de forma determinista. La comparación se hizo por pares, episodio contra episodio, con intervalos de confianza por remuestreo y la prueba de Wilcoxon. Además se evaluó la robustez: las políticas ajustadas para el escenario estable se probaron con demanda alta y con demanda estacional.

## 7. Resultados

### 7.1. Aprendizaje en LunarLander

Los diez entrenamientos completaron los 600 episodios. La Figura 1 muestra la recompensa promedio móvil de 100 episodios. Las curvas de ambos algoritmos son casi indistinguibles: parten de unos −200 puntos, cruzan el umbral de 200 alrededor del episodio 270 y se estabilizan entre 250 y 270 puntos. En promedio la media móvil alcanzó 200 en el episodio 271 con DQN y en el 271 con Double DQN.

**Figura 1.** Recompensa promedio móvil de 100 episodios, media y rango de cinco semillas. Archivo: figuras/fig01_curva_aprendizaje.png

En los últimos 100 episodios del entrenamiento, con exploración casi nula, DQN obtuvo en promedio 266.5 puntos y un 98 % de éxitos, y Double DQN 251.8 puntos y un 92 % de éxitos. Esta diferencia se debe sobre todo a una semilla de Double DQN, la semilla 0, cuyo desempeño cayó al final del entrenamiento, como se aprecia en la Figura 2. La diferencia no es significativa, con p = 0.21 en la prueba de Welch.

**Figura 2.** Curvas de aprendizaje por semilla. Archivo: figuras/fig02_curvas_por_semilla.png

El entrenamiento de Double DQN tomó en promedio 885 segundos y el de DQN 832 segundos, unos 6 % más, lo que coincide con el cálculo adicional que requiere su objetivo.

### 7.2. Evaluación final sin exploración

La Tabla 3 resume la evaluación en las 100 condiciones comunes.

**Tabla 3.** Evaluación final sin exploración, 5 semillas por 100 episodios.

| Métrica | DQN | Double DQN | Agente aleatorio |
|---|---|---|---|
| Recompensa media | 237.1 | 226.9 | −172.7 |
| Desviación estándar | 69.7 | 80.0 | 105.5 |
| Éxito, retorno de 200 o más | 74.0 % | 76.2 % | 0 % |
| Aterrizajes con la nave en reposo | 75.4 % | 77.2 % | 0 % |
| Aterrizajes dentro de la plataforma | 69.0 % | 66.2 % | 0 % |
| Choques | 2.2 % | 10.4 % | 92.0 % |
| Tiempo agotado | 22.4 % | 12.4 % | 0 % |
| Duración media en pasos | 414 | 362 | 91 |

Ambos algoritmos superan con amplitud al agente aleatorio. Entre ellos, las diferencias son pequeñas y cambian de signo según la métrica. La Figura 3 muestra cómo terminan los episodios: DQN falla sobre todo porque se queda flotando hasta agotar el tiempo, mientras que Double DQN choca con más frecuencia, aunque esto se concentra en la semilla 0.

**Figura 3.** Distribución de los resultados de los episodios de evaluación. Archivo: figuras/fig05_resultados_episodios.png

**Figura 4.** Recompensa media de evaluación por semilla de entrenamiento. Archivo: figuras/fig06_resultado_por_semilla.png

La Tabla 4 presenta las pruebas estadísticas. Ninguna diferencia alcanza significación al 5 %. El tamaño del efecto en la recompensa es pequeño, d = −0.26, y los intervalos de confianza de las medias se superponen casi por completo: de 217.6 a 257.5 para DQN y de 185.4 a 258.0 para Double DQN.

**Tabla 4.** Comparación estadística de Double DQN frente a DQN, unidad de análisis la semilla, n = 5 por grupo.

| Variable | Double DQN | DQN | Diferencia | p de Welch | p de Mann-Whitney | d de Cohen |
|---|---|---|---|---|---|---|
| Recompensa de evaluación | 226.9 | 237.1 | −10.2 | 0.70 | 0.84 | −0.26 |
| Tasa de éxito | 0.762 | 0.740 | 0.022 | 0.86 | 0.68 | 0.12 |
| Sesgo de Q | −20.0 | −26.0 | 6.0 | 0.63 | 0.69 | 0.32 |
| Recompensa, últimos 100 episodios | 251.8 | 266.5 | −14.7 | 0.21 | 0.10 | −0.93 |

En los últimos 100 episodios de entrenamiento, con ε = 0.01, el éxito superó el 90 %. En la evaluación greedy del modelo final fue de 74.0 % en DQN y 76.2 % en Double DQN. En DQN predominó el tiempo agotado entre los episodios sin aterrizaje y en Double DQN 43 de los 52 choques correspondieron a la semilla 0. Las diferencias de política, semillas y etapa de entrenamiento impiden atribuir la brecha solo a la exploración.

### 7.3. Evolución a lo largo del entrenamiento

La Figura 5 resume 20 episodios greedy por checkpoint y por modelo. Los checkpoints 0, 50 y 100 registraron cero aterrizajes. Entre los puntos observados, el checkpoint 400 tuvo los mayores retornos medios y tasas de éxito, de 92 % para DQN y 87 % para Double DQN. Es una comparación descriptiva sobre un subconjunto de las semillas de evaluación final.

**Figura 5.** Recompensa y tasa de éxito de cada checkpoint. Archivo: figuras/fig04_checkpoints.png

### 7.4. Sobreestimación de los valores Q

La Figura 6 compara Q y G observado sobre los mismos pasos de los episodios de sondeo. Q − G fue positivo en los checkpoints 50 y 100 y negativo desde el 200. La prueba exploratoria del checkpoint final, con las semillas de evaluación final, dio p = 0.629 en Welch para el diagnóstico. La comparación permanece inconcluyente con cinco semillas por algoritmo.

**Figura 6.** Sesgo de los valores Q y comparación con el retorno descontado observado. Archivo: figuras/fig03_sesgo_q.png

**Tabla 5.** Sesgo medio de Q por checkpoint, promedio de 5 semillas y 10 episodios de sondeo.

| Episodio | DQN | Double DQN |
|---|---|---|
| 50 | 20.2 | 20.1 |
| 100 | 29.9 | 29.0 |
| 200 | −5.4 | −3.9 |
| 300 | −16.3 | −26.4 |
| 400 | −24.2 | −29.9 |
| 500 | −18.4 | −17.6 |
| 600 | −24.5 | −25.0 |

La Figura 7 complementa el análisis con la pérdida, el valor Q máximo medio y la duración de los episodios durante el entrenamiento.

**Figura 7.** Pérdida, valor Q máximo y duración de los episodios. Archivo: figuras/fig07_perdida_q_duracion.png

### 7.5. Gestión de inventarios

En la Figura 8 las curvas muestran una subida inicial del beneficio y una etapa posterior con variación entre semillas. Este registro descriptivo corresponde a los episodios observados del entrenamiento.

**Figura 8.** Beneficio por episodio durante el entrenamiento de PPO. Archivo: figuras/fig09_entrenamiento_ppo.png

Al observar las decisiones del agente se aprecia que PPO descubrió por sí solo una regla del mismo tipo que (s, S): no pide nada mientras tiene inventario suficiente y, cuando este baja de unas 30 unidades, hace un pedido grande de 70 a 95 unidades. La Tabla 6 y la Figura 9 resumen la evaluación.

**Tabla 6.** Beneficio medio por episodio de 60 días, 200 escenarios de evaluación.

| Escenario | (s, S) | PPO, media de 3 semillas | Diferencia PPO menos (s, S) | IC 95 % | Episodios en que gana PPO |
|---|---|---|---|---|---|
| Estable | 6 306.2 | 6 205.5 | −100.7 | −107.2 a −94.3 | 2 de 200 |
| Estacional | 6 189.4 | 6 172.0 | −17.4 | −27.9 a −6.8 | 72 de 200 |
| Alta | 10 330.0 | 10 262.0 | −68.0 | −77.5 a −58.4 | 32 de 200 |

**Figura 9.** Beneficio medio por escenario. Archivo: figuras/fig10_beneficio_escenarios.png

**Figura 10.** Distribución de las diferencias pareadas. Archivo: figuras/fig11_diferencia_pareada.png

En los tres escenarios la política clásica obtuvo un beneficio algo mayor. La diferencia es pequeña en términos relativos: PPO logró el 98.4 % del beneficio de (s, S) en el escenario estable, el 99.7 % en el estacional y el 99.3 % con demanda alta, pero es estadísticamente significativa, con p menor que 0.01 en los tres casos para la media de las semillas según la prueba de Wilcoxon. En el escenario estacional dos de las tres semillas de PPO no se distinguen de (s, S) con la prueba t pareada.

La Tabla 7 explica de dónde proviene la diferencia en el escenario estable. Ambas políticas vendieron prácticamente lo mismo y atendieron más del 99.7 % de la demanda. PPO, sin embargo, mantuvo en promedio unas 6 unidades más en el almacén y realizó algunos pedidos más, lo que elevó sus costos de almacenamiento y de pedidos.

**Tabla 7.** Composición económica en el escenario estable, media por episodio.

| Concepto | (s, S) | PPO |
|---|---|---|
| Ingresos por ventas | 14 326.8 | 14 320.5 |
| Costo de adquisición | 7 182.5 | 7 382.2 |
| Costo de pedidos | 564.8 | 588.7 |
| Costo de almacenamiento | 512.2 | 583.8 |
| Penalizaciones | 11.2 | 13.3 |
| Inventario promedio | 42.7 | 48.7 |
| Número de pedidos | 14.1 | 14.7 |
| Beneficio | 6 306.2 | 6 205.5 |

El mayor costo de adquisición de PPO se compensa casi por completo con el valor residual del inventario final, que se reconoce a precio de costo.

**Figura 11.** Costos operativos por escenario y política. Archivo: figuras/fig12_costos.png

Al transferir las políticas de demanda estable a demanda alta, el nivel de servicio medio bajó a 97.5 % en PPO y 96.8 % en (s, S). La diferencia de beneficio fue −0.7 u.m. con IC 95 % de −29.3 a 27.5. En demanda estacional, la diferencia fue −57.8 u.m. para PPO. La política aleatoria obtuvo 3 623 u.m. en demanda estable, con inventario y costos de pedidos más altos.

## 8. Discusión

### 8.1. DQN frente a Double DQN

La comparación en LunarLander es inconcluyente para el retorno final. Los resultados de Atari de van Hasselt et al. (2016) corresponden a tareas y presupuestos distintos. En este estudio el diagnóstico se limita al Q de la acción greedy y a su retorno observado. Una comparación del sesgo de maximización requeriría estados compartidos y referencias más precisas de valor por acción.

El rezago de la red objetivo y la propagación de recompensas tardías podrían contribuir a las diferencias Q − G observadas. El experimento carece de una intervención que aísle sus efectos. La desigualdad entre los objetivos DQN y Double DQN vale cuando se evalúan sobre el mismo conjunto de redes; los pesos entrenados pueden diferir.

La exploración residual podría cambiar algunas trayectorias. Para aislar su efecto, se podría evaluar el mismo checkpoint con y sin exploración usando las mismas semillas del entorno.

El checkpoint 400 alcanzó el mayor retorno medio en las 20 semillas observadas por modelo. Para seleccionarlo como modelo final haría falta una validación independiente de la evaluación final.

### 8.2. PPO frente a la política (s, S)

La regla (s, S) es competitiva en la rejilla de calibración. La demanda semanal no estacionaria, el horizonte finito y el límite de pedido hacen necesaria una comparación específica para medir su distancia respecto del óptimo. El beneficio de PPO se aproxima al de la regla ajustada. El experimento no identifica la estructura interna de las decisiones de PPO.

Las diferencias de beneficio son pequeñas en relación con el beneficio total. El intervalo pareado usa 200 demandas y condiciona a los tres modelos PPO por escenario. En demanda estable, PPO registra mayores costos de almacenamiento y pedidos. En estacional la diferencia en costos de pedido es mayor y PPO mantiene menos unidades en promedio. Los componentes describen el balance económico observado.

El escenario estacional era el único donde PPO tenía información que (s, S) no usa, el día de la semana. Allí la diferencia fue la menor y dos de las tres semillas no se distinguieron de la política clásica. Aun así, el agente no logró convertir esa información en una ventaja clara. Una política (s, S) con valores distintos por día de la semana, o un entrenamiento más largo, podrían aclarar si esa ventaja potencial existe.

La transferencia a demanda alta muestra una diferencia de beneficio incierta y menor servicio para ambas políticas. La transferencia estacional favorece descriptivamente a la regla calibrada en demanda estable. Estos dos escenarios limitan el alcance de cualquier afirmación sobre generalización.

### 8.3. Limitaciones

El estudio lunar usa cinco pares de semillas y una configuración compartida. Las sondas Q recorren estados diferentes según la política y están condicionadas a la cola observable. El estudio de inventario usa un producto, reposición inmediata, ventas perdidas y parámetros ilustrativos. Sus tres modelos por escenario tienen semillas de vectorización históricas solapadas y un horizonte sin observación del tiempo restante.

## 9. Conclusiones

1. DQN y Double DQN, implementados desde cero, aprendieron a aterrizar el módulo lunar en 600 episodios. Ambos superaron el umbral de 200 puntos, con recompensas finales de 237.1 y 226.9 sin exploración, frente a −172.7 de un agente aleatorio.
2. No se encontró una diferencia estadísticamente significativa entre DQN y Double DQN en recompensa, tasa de éxito ni sesgo de Q. Con la evidencia obtenida no puede afirmarse la superioridad de ninguno en este problema.
3. El diagnóstico Q − G observado fue positivo al inicio y negativo al final en las sondas. Su interpretación se limita a los estados visitados y a los retornos observados.
4. Las tasas de éxito de entrenamiento y evaluación difieren. El tiempo agotado representó el 22.4 % de las evaluaciones DQN y el 12.4 % de Double DQN.
5. PPO alcanzó entre el 98.4 % y el 99.7 % del beneficio medio de la regla ajustada, con servicio superior al 99 % en los escenarios propios.
6. Los resultados de inventario comparan las políticas entrenadas bajo los escenarios y parámetros evaluados. La incertidumbre sobre nuevos entrenamientos exige más semillas de PPO.

## 10. Recomendaciones

1. Ampliar las semillas de entrenamiento tras definir una diferencia de rendimiento de interés y un diseño pareado.
2. Evaluar ambos algoritmos en entornos con más acciones o con recompensas más ruidosas, donde la teoría anticipa una sobreestimación mayor.
3. Seleccionar el modelo final según su desempeño en episodios de validación y no simplemente el último guardado.
4. Reportar siempre resultados con y sin exploración, porque pueden diferir de forma notable.
5. Extender el entorno de inventario con plazos de entrega, varios productos o demanda que cambia en el tiempo, situaciones donde las reglas clásicas dejan de ser óptimas y el aprendizaje por refuerzo puede aportar más.
6. Comparar PPO con una política (s, S) que tenga valores distintos para cada día de la semana, para medir con justicia el valor de la información estacional.

## 11. Referencias

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems, 34*, 29304–29320. https://doi.org/10.48550/arXiv.2108.13264

Bellman, R. (1957). *Dynamic programming*. Princeton University Press.

Boute, R. N., Gijsbrechts, J., van Jaarsveld, W., & Vanvuchelen, N. (2022). Deep reinforcement learning for inventory control: A roadmap. *European Journal of Operational Research, 298*(2), 401–412. https://doi.org/10.1016/j.ejor.2021.07.016

Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management, 24*(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). Deep reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1). https://doi.org/10.1609/aaai.v32i1.11694

Konda, V. R., & Tsitsiklis, J. N. (2000). Actor-critic algorithms. *Advances in Neural Information Processing Systems, 12*, 1008–1014.

Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and teaching. *Machine Learning, 8*(3–4), 293–321. https://doi.org/10.1007/BF00992699

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533. https://doi.org/10.1038/nature14236

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*. https://doi.org/10.48550/arXiv.1912.01703

Puterman, M. L. (1994). *Markov decision processes: Discrete stochastic dynamic programming*. Wiley.

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021). Stable-Baselines3: Reliable reinforcement learning implementations. *Journal of Machine Learning Research, 22*(268), 1–8. https://jmlr.org/papers/v22/20-1364.html

Scarf, H. (1960). The optimality of (S, s) policies in the dynamic inventory problem. En K. J. Arrow, S. Karlin, & P. Suppes (Eds.), *Mathematical methods in the social sciences* (pp. 196–202). Stanford University Press.

Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1506.02438

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms*. arXiv. https://doi.org/10.48550/arXiv.1707.06347

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2.ª ed.). MIT Press.

Thrun, S., & Schwartz, A. (1993). Issues in using function approximation for reinforcement learning. En M. Mozer, P. Smolensky, D. Touretzky, J. Elman, & A. Weigend (Eds.), *Proceedings of the 1993 Connectionist Models Summer School* (pp. 255–263). Lawrence Erlbaum.

Towers, M., Kwiatkowski, A., Terry, J., Balis, J. U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J. J., Tan, H., & Younis, O. G. (2024). *Gymnasium: A standard interface for reinforcement learning environments*. arXiv. https://doi.org/10.48550/arXiv.2407.17032

van Hasselt, H. (2010). Double Q-learning. *Advances in Neural Information Processing Systems, 23*, 2613–2621.

van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence, 30*(1). https://doi.org/10.1609/aaai.v30i1.10295

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698

## 12. Anexos

**Anexo A. Fórmulas utilizadas.** Ver FORMULAS.md.

**Anexo B. Hiperparámetros completos.** Ver HIPERPARAMETROS.csv.

**Anexo C. Tablas de resultados completas.** Carpeta tablas/, con resultados por semilla, por checkpoint, pruebas estadísticas y métricas económicas por política.

**Anexo D. Registro de entrenamientos.** Ver REGISTRO_ENTRENAMIENTOS.md.

**Anexo E. Capturas de la aplicación Reinforcement Lab.** Carpeta capturas/. Se recomiendan para el documento final:

- capturas/05_lunar_evolucion_ep0.png y capturas/04_lunar_evolucion_ep600.png, la misma condición inicial antes y después del entrenamiento.
- capturas/06_lunar_comparacion.png, DQN y Double DQN ante la misma condición inicial.
- capturas/10_inventario_comparacion.png, PPO y (s, S) ante la misma demanda.
- capturas/09_inventario_individual.png, desglose de la recompensa diaria.

**Anexo F. Figuras adicionales.** Evolución de ε, figuras/fig08_epsilon.png; ajuste de la política (s, S), figuras/fig13_ajuste_ss.png; episodio de ejemplo del inventario, figuras/fig14_trayectoria_inventario.png.

**Anexo G. Código fuente.** Repositorio https://github.com/dayvidjuni/Aprendizaje-por-refduerzo. Los fragmentos esenciales son el cálculo del objetivo en backend/rl_lab/lunar/agent.py, función td_target, y la economía diaria del almacén en backend/rl_lab/inventory/env.py, función day_economics.
