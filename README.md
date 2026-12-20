# Reinforcement Lab

Aplicación web para ejecutar y comparar agentes de aprendizaje por refuerzo:

- DQN y Double DQN en LunarLander-v3 de Gymnasium.
- PPO de Stable-Baselines3 en un entorno de inventarios con demanda Poisson, frente a reglas (s,S) y a la política óptima por programación dinámica.

Los modelos entrenados están incluidos; la aplicación se ejecuta sin volver a entrenar.

## Requisitos

- Windows 10 u 11
- Python 3.11
- Node.js 20 o superior

## Instalación e inicio

```powershell
powershell -ExecutionPolicy Bypass -File scripts\instalar.ps1
powershell -ExecutionPolicy Bypass -File scripts\iniciar.ps1
```

La aplicación queda disponible en http://127.0.0.1:8000.

Inicio manual:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r backend\requirements.txt
cd frontend
npm ci
npm run build
cd ..\backend
..\.venv\Scripts\python -m uvicorn rl_lab.api.main:app --host 127.0.0.1 --port 8000
```

## Estructura

| Carpeta | Contenido |
|---|---|
| `backend/rl_lab/lunar` | Agente DQN y Double DQN, entrenamiento y evaluación |
| `backend/rl_lab/inventory` | Entorno Gymnasium de inventarios, reglas (s,S), simulador vectorizado y programación dinámica |
| `backend/rl_lab/exp2` | Entrenamiento PPO, validación, prueba, búsqueda de hiperparámetros y estadística |
| `backend/rl_lab/api` | API FastAPI |
| `frontend` | Interfaz React y TypeScript |
| `experiments` | Modelos y resultados de la primera versión del experimento |
| `experiments_v2` | Modelos corregidos, selecciones por validación, tablas de programación dinámica, reglas calibradas y estadísticas |
| `scripts` | Instalación, inicio y orquestación de entrenamientos |

## Volver a entrenar

```powershell
.venv\Scripts\python scripts\rl_master.py iniciar --workers 4
.venv\Scripts\python scripts\rl_master.py estado
```
