import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_unknown_phase_400():
    res = client.post("/bqml", json={})
    assert res.status_code == 400
    assert res.json() == {"error": "INVALID_INPUT"}

    res2 = client.post("/bqml", json={"phase": "unknown"})
    assert res2.status_code == 400
    assert res2.json() == {"error": "INVALID_INPUT"}

def test_select_and_evaluate_success_flow():
    select_payload = {
        "phase": "select",
        "runId": "run_test_001",
        "forbiddenFeatures": ["leak_feat"],
        "numTrialsLimit": 10,
        "rows": [
            {
                "id": "r1",
                "entity": "user1",
                "eventTime": "2026-01-01T10:00:00Z",
                "predictionTime": "2026-01-01T12:00:00Z",
                "version": 1,
                "split": "TRAIN",
                "features": {
                    "f1": {"value": 10, "availableAt": "2026-01-01T11:00:00Z"},
                    "leak_feat": {"value": 99, "availableAt": "2026-01-01T11:00:00Z"}
                }
            },
            {
                "id": "r2",
                "entity": "user2",
                "eventTime": "2026-01-01T10:00:00Z",
                "predictionTime": "2026-01-01T12:00:00Z",
                "version": 1,
                "split": "EVAL",
                "features": {
                    "f1": {"value": 20, "availableAt": "2026-01-01T11:00:00Z"},
                    "leak_feat": {"value": 99, "availableAt": "2026-01-01T11:00:00Z"}
                }
            }
        ],
        "trials": [
            {"trialId": 9, "status": "SUCCEEDED", "evalMetric": 0.9},
            {"trialId": 4, "status": "SUCCEEDED", "evalMetric": 0.9}
        ]
    }

    res = client.post("/bqml", json=select_payload)
    assert res.status_code == 200
    s_data = res.json()
    assert s_data["runId"] == "run_test_001"
    # Equal metrics 0.9 for trial 9 and 4 select trial 4!
    assert s_data["selectedTrialId"] == 4
    assert s_data["featureNames"] == ["f1"]
    assert "leak_feat" not in s_data["featureNames"]
    assert s_data["trainRowIds"] == ["r1"]
    assert s_data["evalRowIds"] == ["r2"]
    assert s_data["reasonCodes"] == []
    digest = s_data["datasetDigest"]
    assert digest is not None

    # Test Replay identical payload -> 200 OK
    replay_res = client.post("/bqml", json=select_payload)
    assert replay_res.status_code == 200
    assert replay_res.json() == s_data

    # Test Conflict modified payload -> 409
    modified_payload = dict(select_payload)
    modified_payload["numTrialsLimit"] = 5
    conflict_res = client.post("/bqml", json=modified_payload)
    assert conflict_res.status_code == 409
    assert conflict_res.json() == {"error": "RUN_ID_CONFLICT"}

    # Evaluate phase
    eval_payload = {
        "phase": "evaluate",
        "runId": "run_test_001",
        "selectedTrialId": 4,
        "datasetDigest": digest,
        "metricFloor": 0.8,
        "requiredSlices": {"critical": 0.75},
        "rows": [
            {"label": 1, "prediction": 1, "slice": "critical"},
            {"label": 0, "prediction": 0, "slice": "critical"}
        ],
        "bytesProcessed": 1000,
        "maxBytes": 2000
    }

    res_eval = client.post("/bqml", json=eval_payload)
    assert res_eval.status_code == 200
    e_data = res_eval.json()
    assert e_data["decision"] == "admit"
    assert e_data["criticalSlicePass"] is True
    assert e_data["testMetric"] == 1.0
    assert e_data["reasonCodes"] == []
