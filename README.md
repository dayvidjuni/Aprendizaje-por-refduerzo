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
| Diagnóstico Q − G observado | positivo en los checkpoints 50 y 100, negativo desde el 200 en las sondas. La comparación final entre algoritmos fue inconcluyente |
| Inventarios, beneficio PPO / (s, S) | estable 98.4 %, estacional 99.7 %, demanda alta 99.3 % |

Detalle completo en [docs/academic/RESULTADOS_ACADEMICOS.md](docs/academic/RESULTADOS_ACADEMICOS.md) y ensayo en [docs/academic/BORRADOR_ENSAYO.md](docs/academic/BORRADOR_ENSAYO.md).

## Requisitos

- Windows 10 u 11
- Python 3.11, disponible con el lanzador `py`
- Node.js 24 LTS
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
npm ci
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

Los modelos y los resultados publicados están en `experiments/`. Puedes contrastarlos con nuevas inferencias sin escribir en esa carpeta.

```powershell
.\.venv\Scripts\python.exe scripts\verify_experiments.py
.\.venv\Scripts\python.exe scripts\make_academic_figures.py
```

Desde `backend`, `python -m rl_lab.lunar.evaluate --skip-checkpoints` vuelve a evaluar los modelos finales del clon y conserva las filas intermedias existentes. Para reevaluar los 80 checkpoints se requieren los archivos intermedios de todas las semillas. Se publicaron los de la semilla 0 y los diez finales.

Para entrenar en un directorio aparte, los módulos `rl_lab.lunar.train` y `rl_lab.inventory.train_ppo` aceptan `--root`. LunarLander guarda el estado de reanudación cada 25 episodios. Los modelos PPO incluidos corresponden al protocolo histórico. El entrenador actual usa el tiempo restante como entrada, termina el episodio al liquidar el inventario y separa las semillas de los entornos vectorizados. Ver [EXPERIMENTS.md](EXPERIMENTS.md).

## Pruebas

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
cd ..\frontend
npm test
```

Con la compilación servida en el puerto 8000, `python scripts/verify_browser.py` comprueba las simulaciones y las descargas en Chromium. Para esta prueba instala Playwright con `python -m pip install playwright` y `python -m playwright install chromium` en el mismo entorno.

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

Los hallazgos y el alcance de la verificación están en [AUDITORIA_FINAL.md](AUDITORIA_FINAL.md).

## Créditos

LunarLander pertenece a Gymnasium, Farama Foundation. PPO proviene de Stable-Baselines3. El logotipo pertenece a la Universidad Nacional del Altiplano y se usa con fines académicos.
