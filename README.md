# BigQuery ML Leakage-Safe Experiment Gate Service

Stateful two-phase experiment gate server for `POST /bqml`.

## Endpoints
- `POST /bqml`: Supports `phase: "select"` (Trial Selection) and `phase: "evaluate"` (Frozen Trial Evaluation).
- `GET /`: Health check endpoint.
