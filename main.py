import hashlib
import json
import math
import re
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple, Set
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Leakage-Safe BigQuery ML Experiment Gate")

# In-memory storage for persistent run state
STORE: Dict[str, Dict[str, Any]] = {}

ISO_REGEX = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|([+-])(\d{2}):(\d{2}))?$"
)

def parse_iso(ts_str: str) -> Optional[datetime]:
    if not isinstance(ts_str, str):
        return None
    match = ISO_REGEX.match(ts_str)
    if not match:
        return None
    
    year, month, day, hour, minute, second, frac, tz_str, sign, tz_h, tz_m = match.groups()
    try:
        y, m, d = int(year), int(month), int(day)
        hh, mm, ss = int(hour), int(minute), int(second)
        ms = int(frac.ljust(3, '0')) if frac else 0
        
        if tz_str and tz_str != "Z":
            th, tm = int(tz_h), int(tz_m)
            if th > 14 or (th == 14 and tm != 0) or tm >= 60:
                return None
            offset_mins = th * 60 + tm
            if sign == "-":
                offset_mins = -offset_mins
            tz = timezone(timedelta(minutes=offset_mins))
        else:
            tz = timezone.utc

        dt = datetime(y, m, d, hh, mm, ss, ms * 1000, tzinfo=tz)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None

def compact_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

def is_safe_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= (2**53 - 1)

def is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)

@app.post("/bqml")
async def bqml_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

    phase = body.get("phase")
    if phase == "select":
        return handle_select(body)
    elif phase == "evaluate":
        return handle_evaluate(body)
    else:
        return JSONResponse(status_code=400, content={"error": "INVALID_INPUT"})

def handle_select(body: Dict[str, Any]) -> JSONResponse:
    run_id = body.get("runId")
    
    # Structural validity of runId
    if not isinstance(run_id, str) or not (1 <= len(run_id) <= 128):
        return build_invalid_select_response(run_id if isinstance(run_id, str) else "")

    # Check state persistence & replay conflict
    if run_id in STORE:
        stored_entry = STORE[run_id]
        if stored_entry["request"] == body:
            return JSONResponse(status_code=200, content=stored_entry["response"])
        else:
            return JSONResponse(status_code=409, content={"error": "RUN_ID_CONFLICT"})

    reason_codes = set()
    is_malformed = False

    forbidden_features = body.get("forbiddenFeatures")
    num_trials_limit = body.get("numTrialsLimit")
    rows = body.get("rows")
    trials = body.get("trials")

    # Validate structural fields
    if not isinstance(forbidden_features, list) or not all(isinstance(f, str) for f in forbidden_features):
        reason_codes.add("INVALID_INPUT")
        is_malformed = True

    if not isinstance(num_trials_limit, int) or isinstance(num_trials_limit, bool) or num_trials_limit <= 0:
        reason_codes.add("INVALID_INPUT")
        is_malformed = True

    if not isinstance(rows, list) or len(rows) == 0:
        reason_codes.add("INVALID_INPUT")
        is_malformed = True

    if not isinstance(trials, list):
        reason_codes.add("INVALID_INPUT")
        is_malformed = True

    # Validate Rows
    valid_rows = []
    if isinstance(rows, list) and len(rows) > 0:
        row_ids_seen = set()
        for r in rows:
            if not isinstance(r, dict):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            r_id = r.get("id")
            r_ent = r.get("entity")
            r_etime = r.get("eventTime")
            r_ptime = r.get("predictionTime")
            r_ver = r.get("version")
            r_split = r.get("split")
            r_feats = r.get("features")

            if not (isinstance(r_id, str) and isinstance(r_ent, str) and isinstance(r_split, str)):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            if r_id in row_ids_seen:
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue
            row_ids_seen.add(r_id)

            if r_split not in ("TRAIN", "EVAL"):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            if not is_safe_int(r_ver):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            parsed_etime = parse_iso(r_etime)
            parsed_ptime = parse_iso(r_ptime)
            if not parsed_etime or not parsed_ptime:
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            if not isinstance(r_feats, dict):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            feats_valid = True
            parsed_feats = {}
            for fname, fval in r_feats.items():
                if not isinstance(fname, str) or not isinstance(fval, dict):
                    feats_valid = False
                    break
                avail_at = fval.get("availableAt")
                parsed_avail = parse_iso(avail_at)
                if not parsed_avail:
                    feats_valid = False
                    break
                parsed_feats[fname] = {
                    "value": fval.get("value"),
                    "availableAt_dt": parsed_avail
                }

            if not feats_valid:
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            valid_rows.append({
                "id": r_id,
                "entity": r_ent,
                "eventTime_dt": parsed_etime,
                "predictionTime_dt": parsed_ptime,
                "version": r_ver,
                "split": r_split,
                "features": parsed_feats
            })

    # Validate Trials
    valid_trials = []
    if isinstance(trials, list):
        trial_ids_seen = set()
        for t in trials:
            if not isinstance(t, dict):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue
            t_id = t.get("trialId")
            t_status = t.get("status")
            t_metric = t.get("evalMetric")

            if not is_safe_int(t_id) or t_id in trial_ids_seen:
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue
            trial_ids_seen.add(t_id)

            if t_status not in ("SUCCEEDED", "FAILED"):
                reason_codes.add("INVALID_INPUT")
                is_malformed = True
                continue

            valid_trials.append({
                "trialId": t_id,
                "status": t_status,
                "evalMetric": t_metric
            })

        if isinstance(num_trials_limit, int) and num_trials_limit > 0:
            if len(trials) > num_trials_limit:
                reason_codes.add("TRIAL_LIMIT_EXCEEDED")
                is_malformed = True

    # Processing Deduplication & Feature Filtering if not malformed
    train_row_ids = []
    eval_row_ids = []
    eligible_feature_names = []
    dataset_digest = None

    if not is_malformed:
        # Deduplicate rows by [entity, UTC(eventTime)]
        groups: Dict[Tuple[str, datetime], List[dict]] = {}
        for r in valid_rows:
            key = (r["entity"], r["eventTime_dt"])
            groups.setdefault(key, []).append(r)

        retained_rows = []
        for key, items in groups.items():
            # Winner: highest version, then smallest ID bytes
            items.sort(key=lambda x: (-x["version"], x["id"].encode("utf-8")))
            retained_rows.append(items[0])

        # Separate TRAIN and EVAL row IDs
        for r in retained_rows:
            if r["split"] == "TRAIN":
                train_row_ids.append(r["id"])
            elif r["split"] == "EVAL":
                eval_row_ids.append(r["id"])

        train_row_ids.sort(key=lambda x: x.encode("utf-8"))
        eval_row_ids.sort(key=lambda x: x.encode("utf-8"))

        # Find eligible features
        # Must appear in every retained row, not forbidden, and availableAt <= predictionTime
        forbidden_set = set(forbidden_features)
        if retained_rows:
            common_features = set(retained_rows[0]["features"].keys())
            for r in retained_rows[1:]:
                common_features &= set(r["features"].keys())

            for fname in common_features:
                if fname in forbidden_set:
                    continue
                # Point-in-time check across all retained rows
                pit_safe = True
                for r in retained_rows:
                    if r["features"][fname]["availableAt_dt"] > r["predictionTime_dt"]:
                        pit_safe = False
                        break
                if pit_safe:
                    eligible_feature_names.append(fname)

            eligible_feature_names.sort(key=lambda x: x.encode("utf-8"))

        # Compute datasetDigest
        digest_obj = {
            "trainRowIds": train_row_ids,
            "evalRowIds": eval_row_ids,
            "featureNames": eligible_feature_names
        }
        digest_bytes = json.dumps(digest_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        dataset_digest = hashlib.sha256(digest_bytes).hexdigest()

    # Trial Selection
    selected_trial_id = None
    eligible_trials = [
        t for t in valid_trials
        if t["status"] == "SUCCEEDED" and is_finite_number(t["evalMetric"])
    ]

    if not eligible_trials:
        reason_codes.add("NO_SUCCESSFUL_TRIAL")
    elif not is_malformed:
        # Maximize evalMetric, break exact ties with smallest integer trialId
        eligible_trials.sort(key=lambda x: (-float(x["evalMetric"]), x["trialId"]))
        selected_trial_id = eligible_trials[0]["trialId"]

    # Any reason code present makes selectedTrialId null
    if reason_codes:
        selected_trial_id = None

    if is_malformed:
        dataset_digest = None

    sorted_codes = sorted(list(reason_codes), key=lambda x: x.encode("utf-8"))

    response_payload = {
        "runId": run_id,
        "selectedTrialId": selected_trial_id,
        "trainRowIds": train_row_ids,
        "evalRowIds": eval_row_ids,
        "featureNames": eligible_feature_names,
        "datasetDigest": dataset_digest,
        "reasonCodes": sorted_codes
    }

    # Persist state
    STORE[run_id] = {
        "request": body,
        "response": response_payload
    }

    return JSONResponse(status_code=200, content=response_payload)

def build_invalid_select_response(run_id: str) -> JSONResponse:
    res = {
        "runId": run_id,
        "selectedTrialId": None,
        "trainRowIds": [],
        "evalRowIds": [],
        "featureNames": [],
        "datasetDigest": None,
        "reasonCodes": ["INVALID_INPUT"]
    }
    return JSONResponse(status_code=200, content=res)

def handle_evaluate(body: Dict[str, Any]) -> JSONResponse:
    run_id = body.get("runId")
    selected_trial_id = body.get("selectedTrialId")
    dataset_digest = body.get("datasetDigest")
    metric_floor = body.get("metricFloor")
    required_slices = body.get("requiredSlices")
    rows = body.get("rows")
    bytes_processed = body.get("bytesProcessed")
    max_bytes = body.get("maxBytes")

    reason_codes = set()

    # Validate structural fields
    if not isinstance(run_id, str) or not (1 <= len(run_id) <= 128):
        reason_codes.add("INVALID_INPUT")

    if not is_safe_int(selected_trial_id):
        reason_codes.add("INVALID_INPUT")

    if not isinstance(dataset_digest, str) or not re.match(r"^[0-9a-f]{64}$", dataset_digest):
        reason_codes.add("INVALID_INPUT")

    if not is_finite_number(metric_floor) or not (0.0 <= float(metric_floor) <= 1.0):
        reason_codes.add("INVALID_INPUT")

    if not isinstance(required_slices, dict):
        reason_codes.add("INVALID_INPUT")
    else:
        for sname, sfloor in required_slices.items():
            if not isinstance(sname, str) or not is_finite_number(sfloor) or not (0.0 <= float(sfloor) <= 1.0):
                reason_codes.add("INVALID_INPUT")
                break

    if not is_safe_int(bytes_processed) or not is_safe_int(max_bytes):
        reason_codes.add("INVALID_INPUT")

    if not isinstance(rows, list):
        reason_codes.add("INVALID_INPUT")

    # Lineage Verification
    lineage_valid = True
    if isinstance(run_id, str) and run_id in STORE:
        stored_resp = STORE[run_id]["response"]
        stored_trial = stored_resp.get("selectedTrialId")
        stored_digest = stored_resp.get("datasetDigest")

        if stored_trial is None or stored_trial != selected_trial_id or stored_digest != dataset_digest:
            lineage_valid = False
            reason_codes.add("INVALID_LINEAGE")
    else:
        lineage_valid = False
        reason_codes.add("INVALID_LINEAGE")

    # Byte Limit Check
    if is_safe_int(bytes_processed) and is_safe_int(max_bytes):
        if bytes_processed > max_bytes:
            reason_codes.add("BYTE_LIMIT")

    # Rows Verification
    valid_test_rows = []
    has_invalid_row = False

    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict):
                has_invalid_row = True
                break
            lbl = r.get("label")
            pred = r.get("prediction")
            slc = r.get("slice")

            if lbl not in (0, 1) or pred not in (0, 1) or not isinstance(slc, str) or len(slc) == 0:
                has_invalid_row = True
                break

            valid_test_rows.append({
                "label": int(lbl),
                "prediction": int(pred),
                "slice": slc
            })

    if has_invalid_row:
        reason_codes.add("INVALID_TEST_ROW")

    test_metric = None
    has_missing_slice = False
    has_failed_slice_floor = False

    # Accuracy & Slice Floor Evaluation (Only if rows non-empty and no invalid test row)
    if isinstance(rows, list) and len(rows) > 0 and not has_invalid_row:
        total_rows = len(valid_test_rows)
        correct_count = sum(1 for r in valid_test_rows if r["label"] == r["prediction"])
        agg_accuracy = round(correct_count / total_rows, 12)
        test_metric = agg_accuracy

        if is_finite_number(metric_floor) and agg_accuracy < float(metric_floor):
            reason_codes.add("AGGREGATE_FLOOR")

        if isinstance(required_slices, dict):
            slice_groups: Dict[str, List[dict]] = {}
            for r in valid_test_rows:
                slice_groups.setdefault(r["slice"], []).append(r)

            for req_name, req_floor in required_slices.items():
                if req_name not in slice_groups:
                    has_missing_slice = True
                    reason_codes.add(f"MISSING_SLICE:{req_name}")
                else:
                    s_rows = slice_groups[req_name]
                    s_correct = sum(1 for r in s_rows if r["label"] == r["prediction"])
                    s_acc = round(s_correct / len(s_rows), 12)
                    if s_acc < float(req_floor):
                        has_failed_slice_floor = True
                        reason_codes.add(f"SLICE_FLOOR:{req_name}")

    # Calculate criticalSlicePass
    has_invalid_input = "INVALID_INPUT" in reason_codes
    has_invalid_lineage = "INVALID_LINEAGE" in reason_codes

    critical_slice_pass = not (
        has_invalid_input or
        has_invalid_lineage or
        has_invalid_row or
        has_missing_slice or
        has_failed_slice_floor
    )

    decision = "admit" if len(reason_codes) == 0 else "reject"
    sorted_codes = sorted(list(reason_codes), key=lambda x: x.encode("utf-8"))

    return JSONResponse(status_code=200, content={
        "runId": run_id if isinstance(run_id, str) else "",
        "selectedTrialId": selected_trial_id if is_safe_int(selected_trial_id) else None,
        "datasetDigest": dataset_digest if isinstance(dataset_digest, str) else "",
        "testMetric": test_metric,
        "criticalSlicePass": critical_slice_pass,
        "decision": decision,
        "bytesProcessed": bytes_processed if is_safe_int(bytes_processed) else 0,
        "reasonCodes": sorted_codes
    })

@app.get("/")
def health_check():
    return {"status": "ok", "service": "BigQuery ML Experiment Gate"}
