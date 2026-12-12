import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
LOGS = ROOT / "experiments" / "inventory" / "logs"
SCENARIOS = ["estable", "estacional", "alta"]
SEEDS = [0, 1, 2]
PARALLEL = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    queue = [(sc, sd) for sc in SCENARIOS for sd in SEEDS
             if not (ROOT / "experiments" / "inventory" / "ppo" / f"{sc}_s{sd}" / "model.zip").exists()]
    running = []
    while queue or running:
        while queue and len(running) < PARALLEL:
            sc, sd = queue.pop(0)
            log = open(LOGS / f"ppo_{sc}_s{sd}.log", "a", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, "-m", "rl_lab.inventory.train_ppo", "--scenario", sc, "--seed", str(sd)],
                                    cwd=BACKEND, stdout=log, stderr=subprocess.STDOUT)
            running.append((proc, log, sc, sd))
            print(f"iniciado {sc} s{sd}", flush=True)
        time.sleep(5)
        for item in running[:]:
            if item[0].poll() is not None:
                item[1].close()
                running.remove(item)
                print(f"terminado {item[2]} s{item[3]} codigo={item[0].returncode}", flush=True)


if __name__ == "__main__":
    main()
