import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
LOGS = ROOT / "experiments" / "lunar" / "logs"
SEEDS = [int(s) for s in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["0", "1", "2", "3", "4"])]
PARALLEL = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def pending():
    jobs = []
    for seed in SEEDS:
        for algo in ("dqn", "ddqn"):
            if not (ROOT / "experiments" / "lunar" / "runs" / f"{algo}_s{seed}" / "DONE").exists():
                jobs.append((algo, seed))
    return jobs


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    queue = pending()
    running = []
    while queue or running:
        while queue and len(running) < PARALLEL:
            algo, seed = queue.pop(0)
            log = open(LOGS / f"{algo}_s{seed}.log", "a", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-m", "rl_lab.lunar.train", "--algo", algo, "--seed", str(seed)],
                cwd=BACKEND,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            running.append((proc, log, algo, seed))
            print(f"iniciado {algo} s{seed} pid={proc.pid}", flush=True)
        time.sleep(5)
        for item in running[:]:
            proc, log, algo, seed = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                print(f"terminado {algo} s{seed} codigo={proc.returncode}", flush=True)


if __name__ == "__main__":
    main()
