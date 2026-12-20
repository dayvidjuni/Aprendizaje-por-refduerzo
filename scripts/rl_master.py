import argparse
import ctypes
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

EXP2 = ROOT / "experiments_v2"
STATE = EXP2 / "ESTADO_EXPERIMENTOS.json"
LOGS = EXP2 / "logs"
STOP = EXP2 / "STOP"
STOP_NOW = EXP2 / "STOP_NOW"
PIDFILE = EXP2 / "master.pid"
BELOW_NORMAL = 0x00004000


def free_ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024 ** 3


def load_jobs():
    import rl_lab.exp2.jobs as jm
    importlib.reload(jm)
    return jm.build_jobs()


def is_done(job):
    f = Path(job["done"]["file"])
    if not f.exists():
        return False
    exp = job["done"].get("expected")
    return exp is None or f.read_text(encoding="utf-8").strip() == str(exp)


def read_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"jobs": {}}


def write_state(state):
    EXP2.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, STATE)


def summary(state, jobs):
    by_phase = {}
    for jid, job in jobs.items():
        st = state["jobs"].get(jid, {}).get("status", "pendiente")
        if is_done(job):
            st = "terminado"
        ph = by_phase.setdefault(job["phase"], {"terminado": 0, "ejecutando": 0, "pendiente": 0, "fallido": 0})
        ph[st] = ph.get(st, 0) + 1
    durs = {}
    for jid, s in state["jobs"].items():
        if s.get("status") == "terminado" and s.get("duration") and jid in jobs:
            durs.setdefault(jobs[jid]["group"], []).append(s["duration"])
    remaining = 0.0
    for jid, job in jobs.items():
        if not is_done(job):
            d = durs.get(job["group"])
            remaining += (sum(d) / len(d)) if d else 900
    return by_phase, remaining


def run(workers, phases, min_ram):
    EXP2.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    STOP.unlink(missing_ok=True)
    STOP_NOW.unlink(missing_ok=True)
    PIDFILE.write_text(str(os.getpid()), encoding="utf-8")
    state = read_state()
    for jid, s in state["jobs"].items():
        if s.get("status") == "ejecutando":
            s["status"] = "interrumpido"
    running = {}
    while True:
        jobs = load_jobs()
        if STOP_NOW.exists():
            for jid, (proc, log) in running.items():
                proc.terminate()
                state["jobs"][jid]["status"] = "detenido"
            write_state(state)
            break
        for jid, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                s = state["jobs"][jid]
                s["end"] = datetime.now().isoformat(timespec="seconds")
                s["duration"] = time.time() - s["t0"]
                s["returncode"] = proc.returncode
                s["status"] = "terminado" if proc.returncode == 0 and is_done(jobs[jid]) else "fallido"
                del running[jid]
        pending = [jid for jid, j in jobs.items() if not is_done(j) and jid not in running
                   and state["jobs"].get(jid, {}).get("status") != "fallido"
                   and (not phases or any(j["phase"].startswith(p) for p in phases))]
        while pending and len(running) < workers and not STOP.exists() and free_ram_gb() > min_ram:
            jid = pending.pop(0)
            job = jobs[jid]
            log = open(LOGS / f"{jid}.log", "a", encoding="utf-8")
            proc = subprocess.Popen(job["cmd"], cwd=BACKEND, stdout=log, stderr=subprocess.STDOUT, creationflags=BELOW_NORMAL)
            running[jid] = (proc, log)
            state["jobs"][jid] = {"status": "ejecutando", "phase": job["phase"], "start": datetime.now().isoformat(timespec="seconds"),
                                  "t0": time.time(), "pid": proc.pid, "log": str(LOGS / f"{jid}.log"),
                                  "attempts": state["jobs"].get(jid, {}).get("attempts", 0) + 1}
        by_phase, remaining = summary(state, jobs)
        state["resumen"] = by_phase
        state["estimacion_restante_horas"] = round(remaining / max(workers, 1) / 3600, 2)
        state["actualizado"] = datetime.now().isoformat(timespec="seconds")
        state["workers"] = workers
        write_state(state)
        if not running and (not pending or STOP.exists()):
            break
        time.sleep(10)
    PIDFILE.unlink(missing_ok=True)


def status():
    state = read_state()
    jobs = load_jobs()
    by_phase, remaining = summary(state, jobs)
    running = [j for j, s in state["jobs"].items() if s.get("status") == "ejecutando"]
    failed = [j for j, s in state["jobs"].items() if s.get("status") == "fallido"]
    print(f"actualizado {state.get('actualizado')} | estimacion restante {state.get('estimacion_restante_horas')} h")
    for ph, c in sorted(by_phase.items()):
        print(f"{ph:18s} {c}")
    print(f"ejecutando {len(running)}: {', '.join(running)}")
    if failed:
        print(f"fallidos: {', '.join(failed)}")


def main():
    ap = argparse.ArgumentParser(description="Orquestador de experimentos v2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("iniciar")
    s.add_argument("--workers", type=int, default=9)
    s.add_argument("--fases", nargs="*", default=[])
    s.add_argument("--ram-min", type=float, default=1.5)
    sub.add_parser("estado")
    r = sub.add_parser("reanudar")
    r.add_argument("--workers", type=int, default=9)
    r.add_argument("--fases", nargs="*", default=[])
    r.add_argument("--ram-min", type=float, default=1.5)
    f = sub.add_parser("detener")
    f.add_argument("--ahora", action="store_true")
    a = ap.parse_args()
    if a.cmd == "estado":
        status()
    elif a.cmd == "detener":
        EXP2.mkdir(parents=True, exist_ok=True)
        (STOP_NOW if a.ahora else STOP).write_text("1", encoding="utf-8")
        print("se detendra al terminar los trabajos en curso" if not a.ahora else "deteniendo trabajos en curso")
    else:
        if a.cmd == "reanudar":
            st = read_state()
            for s_ in st["jobs"].values():
                if s_.get("status") in ("fallido", "detenido", "interrumpido"):
                    s_["status"] = "pendiente"
            write_state(st)
        run(a.workers, a.fases, a.ram_min)


if __name__ == "__main__":
    main()
