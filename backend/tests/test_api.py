import pytest
from fastapi.testclient import TestClient

from rl_lab.api.main import app
from rl_lab.paths import INVENTORY_DIR, LUNAR_RUNS

client = TestClient(app)
has_lunar = (LUNAR_RUNS / "dqn_s0" / "checkpoints" / "ep600.pt").exists()
has_ppo = (INVENTORY_DIR / "ppo" / "estable_s0" / "model.zip").exists()


def test_status():
    r = client.get("/api/status")
    assert r.status_code == 200
    assert "lunar_runs" in r.json()


@pytest.mark.skipif(not has_lunar, reason="sin checkpoints")
def test_lunar_inference_and_compare_share_initial_state():
    r = client.post("/api/lunar/compare", json={"train_seed": 0, "checkpoint": 600, "env_seed": 321})
    assert r.status_code == 200
    d = r.json()
    assert d["dqn"]["kind"] == "inferencia"
    assert d["dqn"]["frames"][0]["obs"] == d["ddqn"]["frames"][0]["obs"]


def test_lunar_missing_checkpoint_is_404():
    r = client.post("/api/lunar/run", json={"algo": "dqn", "train_seed": 99, "checkpoint": 600, "env_seed": 1})
    assert r.status_code == 404


def test_lunar_random_agent():
    r = client.post("/api/lunar/run", json={"algo": "aleatorio", "env_seed": 4})
    assert r.status_code == 200 and r.json()["frames"]


@pytest.mark.skipif(not has_ppo, reason="sin modelos PPO")
def test_inventory_warns_when_params_change():
    base = client.post("/api/inventory/simulate", json={"scenario": "estable", "policy": "PPO", "seed": 1})
    changed = client.post("/api/inventory/simulate", json={"scenario": "estable", "policy": "PPO", "seed": 1, "price": 15})
    assert base.json()["warnings"] == []
    assert changed.json()["warnings"]


@pytest.mark.skipif(not has_ppo, reason="sin modelos PPO")
def test_inventory_compare_uses_same_demand():
    d = client.post("/api/inventory/compare", json={"scenario": "alta", "seed": 900000}).json()
    assert [x["demand"] for x in d["PPO"]["days"]] == [x["demand"] for x in d["sS"]["days"]]


def test_inventory_rejects_invalid_ss():
    r = client.post("/api/inventory/simulate", json={"scenario": "estable", "policy": "sS", "s": 50, "S": 40})
    assert r.status_code == 400


def test_export_unknown_is_404():
    assert client.get("/api/export/no_existe.csv").status_code == 404


@pytest.mark.parametrize(("path", "body", "code"), [
    ("/api/lunar/run", {"algo": "aleatorio", "env_seed": -1}, 422),
    ("/api/lunar/compare", {"env_seed": -1}, 422),
    ("/api/inventory/simulate", {"seed": -1}, 422),
    ("/api/inventory/simulate", {"price": -1}, 422),
    ("/api/inventory/simulate", {"policy": "sS", "s": 20}, 400),
    ("/api/inventory/simulate", {"policy": "sS", "s": 20, "S": 151}, 400),
])
def test_invalid_experiment_parameters_return_client_errors(path, body, code):
    assert client.post(path, json=body).status_code == code


def test_q_chart_uses_the_same_steps_for_q_and_g():
    probes = client.get("/api/lunar/results").json()["probes"]
    assert probes
    for point in probes:
        assert point["mean_q"] - point["mean_g"] == pytest.approx(point["q_bias"], abs=1e-8)


def test_lunar_recorded_and_live_replay_match():
    saved = client.get("/api/lunar/replays/dqn_ep600_seed10000").json()
    live = client.post("/api/lunar/run", json={"env_seed": 10000}).json()
    assert live["frames"] == saved["frames"]
    assert live["final"] == saved["final"]
    assert live["terrain"] == saved["terrain"]
