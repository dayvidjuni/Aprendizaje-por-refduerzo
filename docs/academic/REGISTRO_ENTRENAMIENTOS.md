# Registro de entrenamientos

Generado a partir de los archivos de cada corrida. Fecha de ejecución: 12 de diciembre de 2026.

Entorno de software: Python 3.11.0, PyTorch 2.15.0+cpu, Gymnasium 1.4.0, NumPy 2.4.6. Hardware: Intel Core i5-12450H, 12 hilos, 24 GB de RAM, NVIDIA GTX 1650 4 GB no utilizada. Dispositivo de cómputo: CPU, un hilo por proceso.

## LunarLander-v3

Regla de semillas por episodio: semilla de entrenamiento × 100 000 + número de episodio. Semillas de sondeo: 50 000 a 50 009.

| Corrida | Episodios | Pasos | Actualizaciones | Tiempo, s | Media últimos 100 | Éxito últimos 100 | Episodio media móvil ≥ 200 | Estado |
|---|---|---|---|---|---|---|---|---|
| ddqn_s0 | 600 | 226,176 | 56,295 | 853 | 213.1 | 73 % | 258 | completo |
| ddqn_s1 | 600 | 250,666 | 62,417 | 927 | 264.1 | 99 % | 283 | completo |
| ddqn_s2 | 600 | 219,585 | 54,647 | 818 | 266.3 | 100 % | 252 | completo |
| ddqn_s3 | 600 | 240,318 | 59,830 | 911 | 256.0 | 94 % | 259 | completo |
| ddqn_s4 | 600 | 240,028 | 59,758 | 913 | 259.4 | 94 % | 301 | completo |
| dqn_s0 | 600 | 218,528 | 54,383 | 773 | 273.5 | 100 % | 249 | completo |
| dqn_s1 | 600 | 233,473 | 58,119 | 840 | 264.3 | 97 % | 291 | completo |
| dqn_s2 | 600 | 245,259 | 61,065 | 873 | 262.4 | 100 % | 328 | completo |
| dqn_s3 | 600 | 232,348 | 57,838 | 832 | 264.2 | 96 % | 243 | completo |
| dqn_s4 | 600 | 233,225 | 58,057 | 841 | 268.3 | 98 % | 246 | completo |

Archivos por corrida en experiments/lunar/runs/<algo>_s<semilla>/: config.json, episodes.csv, probes.csv, checkpoints/ep000.pt a ep600.pt. Los registros de consola están en experiments/lunar/logs/.

Incidencias: ninguna corrida se interrumpió. La primera evaluación falló al serializar un booleano de NumPy al guardar los episodios de reproducción; se corrigió y se regeneraron solo esos archivos sin repetir las evaluaciones.

## PPO en inventarios

| Corrida | Pasos | Episodios | Tiempo, s | Beneficio últimos 200 episodios |
|---|---|---|---|---|
| estable_s0 | 600,000 | 10,032 | 547 | 6222.1 |
| estable_s1 | 600,000 | 10,032 | 360 | 6244.1 |
| estable_s2 | 600,000 | 10,032 | 358 | 6203.1 |
| estacional_s0 | 600,000 | 10,032 | 357 | 6140.9 |
| estacional_s1 | 600,000 | 10,032 | 356 | 6166.2 |
| estacional_s2 | 600,000 | 10,032 | 356 | 6168.3 |
| alta_s0 | 600,000 | 10,032 | 356 | 10242.8 |
| alta_s1 | 600,000 | 10,032 | 357 | 10284.9 |
| alta_s2 | 600,000 | 10,032 | 356 | 10283.2 |

La corrida estable_s0 se ejecutó primero como validación de la configuración, en paralelo con los entrenamientos de LunarLander, lo que explica su mayor tiempo. Su resultado se conservó porque la configuración no se modificó después.

El beneficio de entrenamiento se registra con la política estocástica de PPO y por eso es algo menor que el de evaluación, que usa acciones deterministas.

## Ajuste de (s, S)

Búsqueda exhaustiva de s entre 0 y 150 y S entre 5 y 150 en pasos de 5, con S > s, sobre 100 escenarios de calibración. Rejillas completas en experiments/inventory/results/ss_grid_<escenario>.csv.
