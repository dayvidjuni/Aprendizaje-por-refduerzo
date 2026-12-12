# Reinforcement Lab

Laboratorio interactivo de aprendizaje por refuerzo desarrollado para el curso de Inteligencia Artificial de la Escuela Profesional de Ingeniería de Sistemas, Universidad Nacional del Altiplano, Puno. Docente: Ing. Sosa Maydana Carlos Boris.

El proyecto resuelve dos retos y los presenta en una aplicación web:

- **Reto 3.** DQN y Double DQN implementados desde cero en PyTorch, entrenados 600 episodios en LunarLander-v3 con cinco semillas cada uno, con análisis de sobreestimación de valores Q.
- **Reto 5.** Entorno propio de gestión de inventarios con demanda Poisson, agente PPO de Stable-Baselines3 y comparación justa contra una política clásica (s, S).

Toda la simulación ocurre en el backend de Python. La interfaz solo dibuja lo que el backend calcula.

## Resultados principales

| Reto | Resultado |
|---|---|
| LunarLander, evaluación greedy en 100 semillas | DQN 237.1 ± 69.7, Double DQN 226.9 ± 80.0, aleatorio −172.7 |
| Diferencia DQN vs. Double DQN | no significativa, Welch p = 0.70, d = −0.26, cinco semillas por algoritmo |
| Sesgo de Q | positivo al inicio en ambos, negativo hacia el final, sin diferencia entre algoritmos |
| Inventarios, beneficio PPO / (s, S) | estable 98.4 %, estacional 99.7 %, demanda alta 99.3 % |

Detalle completo en [docs/academic/RESULTADOS_ACADEMICOS.md](docs/academic/RESULTADOS_ACADEMICOS.md) y ensayo en [docs/academic/BORRADOR_ENSAYO.md](docs/academic/BORRADOR_ENSAYO.md).

## Requisitos

- Windows 10 u 11
- Python 3.11, disponible con el lanzador `py`
- Node.js 20 o superior
- Unos 3 GB libres

Versiones usadas: torch 2.15.0 CPU, gymnasium 1.4.0 con Box2D, stable-baselines3 2.9.2, FastAPI, React 19, Vite 8, TypeScript, Plotly, Framer Motion, KaTeX. La lista exacta está en `backend/requirements-lock.txt` y `frontend/package-lock.json`.

## Instalación en Windows

Opción rápida, desde PowerShell en la carpeta del proyecto:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\instalar.ps1
powershell -ExecutionPolicy Bypass -File scripts\iniciar.ps1
```

Opción manual:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
cd frontend
npm install
npm run build
cd ..\backend
..\.venv\Scripts\python.exe -m uvicorn rl_lab.api.main:app --port 8000
```

Luego abrir http://127.0.0.1:8000.

Para desarrollar la interfaz con recarga en vivo, dejar el backend corriendo y en otra terminal ejecutar `npm run dev` dentro de `frontend`, luego abrir http://127.0.0.1:5173.

Si Box2D falla al instalarse, instalar las Microsoft C++ Build Tools y repetir el paso de requisitos.

## Uso de la aplicación

| Página | Contenido |
|---|---|
| Inicio | propósito y resumen de resultados |
| Fundamentos | diez temas interactivos, de MDP a PPO |
| Laboratorio LunarLander | modos evolución, comparación, aleatorio, experimentación y análisis |
| Laboratorio de inventarios | almacén isométrico día a día, PPO vs. (s, S), controles de demanda |
| Resultados | tablas, figuras y pruebas estadísticas, con exportación CSV |
| Metodología | diseño experimental, semillas e hiperparámetros |
| Acerca | curso, docente, tecnologías |

## Reproducir los experimentos

Los resultados ya están incluidos en `experiments/`. Para regenerarlos:

```powershell
cd backend
..\.venv\Scripts\python.exe -m rl_lab.lunar.train --algo dqn --seed 0 --episodes 600
..\.venv\Scripts\python.exe -m rl_lab.lunar.train --algo ddqn --seed 0 --episodes 600
..\.venv\Scripts\python.exe -m rl_lab.lunar.evaluate
..\.venv\Scripts\python.exe -m rl_lab.inventory.train_ppo --scenario estable --seed 0
..\.venv\Scripts\python.exe -m rl_lab.inventory.evaluate
cd ..
.\.venv\Scripts\python.exe scripts\run_lunar_all.py
.\.venv\Scripts\python.exe scripts\run_ppo_all.py
.\.venv\Scripts\python.exe scripts\make_academic_figures.py
```

`run_lunar_all.py` lanza las diez corridas de LunarLander en paralelo y `run_ppo_all.py` las nueve de PPO. Si un entrenamiento se interrumpe, al volver a ejecutarlo continúa desde el último estado guardado, cada 25 episodios.

Tiempo aproximado en un i5-12450H: 15 minutos por corrida de LunarLander y 10 por corrida de PPO.

## Pruebas

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
cd ..\frontend
npm test
```

29 pruebas de backend, que incluyen la equivalencia al reanudar, la propiedad del objetivo de Double DQN y `check_env`, y 6 pruebas de interfaz.

## Estructura

```
backend/rl_lab/lunar        DQN, Double DQN, entrenamiento y evaluación
backend/rl_lab/inventory    entorno de inventarios, políticas, PPO y evaluación
backend/rl_lab/api          servidor FastAPI
backend/tests               pruebas con pytest
frontend/src                aplicación React
experiments/                registros, checkpoints y resultados
docs/academic               ensayo, métodos, figuras, tablas y capturas
scripts/                    instalación, lanzadores y generación de figuras
```

Documentos de apoyo: [ARCHITECTURE.md](ARCHITECTURE.md), [EXPERIMENTS.md](EXPERIMENTS.md), [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md), [PROGRESS.md](PROGRESS.md), [GUIA_EXPOSICION.md](GUIA_EXPOSICION.md).

## Créditos

LunarLander pertenece a Gymnasium, Farama Foundation. PPO proviene de Stable-Baselines3. El logotipo pertenece a la Universidad Nacional del Altiplano y se usa con fines académicos.
