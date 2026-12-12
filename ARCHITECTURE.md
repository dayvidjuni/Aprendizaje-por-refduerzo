# Arquitectura

## Principio

La ciencia vive en un solo lugar: Python. El navegador nunca simula física ni economía; recibe trayectorias y las anima. Así no hay dos implementaciones que puedan contradecirse.

```
React + Canvas/SVG + Plotly  ──HTTP JSON──▶  FastAPI  ──▶  rl_lab.lunar     (Gymnasium + PyTorch)
                                                     └──▶  rl_lab.inventory (Gymnasium + SB3)
                                                     └──▶  experiments/     (CSV, JSON, .pt, .zip)
```

## Backend

| Módulo | Responsabilidad |
|---|---|
| `rl_lab/paths.py` | rutas del proyecto |
| `lunar/agent.py` | QNetwork 8-256-256-4, ReplayBuffer, `td_target`, DQNAgent; DQN y Double DQN comparten todo salvo `td_target` |
| `lunar/common.py` | creación del entorno, clasificación del resultado, retornos descontados, episodio greedy con sesgo Q y cuadros de animación, terreno |
| `lunar/train.py` | bucle de entrenamiento, sondas de sesgo, checkpoints 0–600, estado de reanudación cada 25 episodios |
| `lunar/evaluate.py` | evaluación final y por checkpoint, agente aleatorio, pruebas estadísticas, repeticiones para la web |
| `inventory/env.py` | `InventoryEnv`, economía diaria, escenarios, envoltura de escala de recompensa |
| `inventory/policies.py` | (s, S), PPO, aleatoria, ajuste de (s, S), semillas separadas |
| `inventory/train_ppo.py` | `check_env`, PPO con 8 entornos, registro por episodio |
| `inventory/evaluate.py` | ajuste, evaluación pareada, robustez, pruebas, trazas día a día |
| `api/main.py` | endpoints y servicio de la aplicación compilada |

### Endpoints

| Ruta | Uso |
|---|---|
| `GET /api/status` | disponibilidad de modelos y resultados |
| `POST /api/lunar/run` | inferencia nueva con un checkpoint real o agente aleatorio |
| `POST /api/lunar/compare` | DQN y Double DQN en la misma semilla |
| `GET /api/lunar/replays[/{name}]` | episodios registrados durante la evaluación |
| `GET /api/lunar/results`, `/api/lunar/training/{algo}/{seed}` | métricas y curvas |
| `GET /api/inventory/scenarios` | escenarios y parámetros de entrenamiento |
| `POST /api/inventory/simulate`, `/api/inventory/compare` | simulación día a día, con avisos si los parámetros difieren del entrenamiento |
| `GET /api/inventory/results` | métricas y pruebas |
| `GET /api/export[/{name}.csv]` | exportación de datos |

Los tres tipos de ejecución se distinguen en la interfaz: episodio registrado, inferencia nueva y entrenamiento. El entrenamiento solo se lanza desde scripts, nunca desde la web.

## Frontend

React 19, TypeScript y Vite. Rutas con HashRouter y carga diferida por página.

| Pieza | Función |
|---|---|
| `LunarCanvas` | dibuja el estado real: nave, patas, terreno, plataforma; partículas solo si la acción real enciende el motor |
| `useEpisodePlayer` | reproducción a 50 pasos por segundo, con reloj compartido en comparación |
| `Warehouse` | almacén isométrico en SVG, cajas proporcionales al inventario real |
| `useDayPlayer` | reproducción día a día con eventos de pedido, venta y faltante |
| `Plot` | fábrica de Plotly con la paleta validada |
| `Tex` | fórmulas con KaTeX |

## Decisiones

- **CPU en lugar de GPU.** Con redes de 256 neuronas y lotes de 128, la transferencia a la GTX 1650 cuesta más que el cálculo. Un proceso por semilla aprovecha los 12 hilos.
- **Semillas por episodio.** Cada episodio se reinicia con semilla × 100000 + índice, así DQN y Double DQN ven las mismas condiciones iniciales en cada episodio de una misma semilla.
- **Demanda pregenerada.** El entorno de inventarios genera los 60 días al reiniciar, de modo que la demanda no depende de la política.
- **Horizonte de inventario.** El entorno incorpora tiempo restante en la observación y termina al liquidar el inventario. En inferencia, el adaptador de PPO proporciona tres entradas cuando carga un modelo histórico.
- **Reanudación exacta.** Se guardan redes, optimizador, memoria, generadores aleatorios y contador de pasos; una prueba compara entrenamiento continuo contra interrumpido.
- **Checkpoints livianos en git.** Solo se versionan los de la semilla 0 completos y los finales de las demás semillas.
