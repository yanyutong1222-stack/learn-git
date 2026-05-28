import asyncio
import csv
import io
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from datasets import ScalerParams, dataset_registry, feature_names_for_dim


SUPPORTED_INSTITUTIONS = ["Bank_A", "Bank_B", "Bank_C", "Bank_D"]
DEFAULT_DATASET_ID = "german_credit"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def binary_cross_entropy(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-8
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(y_prob) + (1.0 - y_true) * np.log(1.0 - y_prob)))


def auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true == 1]
    neg = y_prob[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    comparisons = (pos[:, None] > neg[None, :]).mean()
    ties = (pos[:, None] == neg[None, :]).mean()
    return float(comparisons + 0.5 * ties)


class CreateTaskRequest(BaseModel):
    institutions: list[str] = Field(min_length=2)
    model: str
    rounds: int = Field(ge=1, le=100)
    dataset_id: str = DEFAULT_DATASET_ID


class CreateModelVersionRequest(BaseModel):
    source_model_id: int
    note: str | None = None


class SinglePredictRequest(BaseModel):
    model_id: int
    features: list[float] = Field(min_length=1)


@dataclass
class TaskState:
    task_id: str
    institutions: list[str]
    model: str
    rounds: int
    dataset_id: str = DEFAULT_DATASET_ID
    feature_names: list[str] | None = None
    scaler: ScalerParams | None = None
    client_sizes: dict[str, int] | None = None
    status: str = "created"
    result_history: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.result_history is None:
            self.result_history = []
        if self.client_sizes is None:
            self.client_sizes = {}


class SimulatedHomomorphicEncryptor:
    """Mask-based additive encryption for aggregation simulation."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def encrypt(self, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = self.rng.normal(loc=0.0, scale=0.06, size=params.shape)
        encrypted = params + mask
        return encrypted, mask


class FederatedTrainer:
    def __init__(self, task: TaskState, broker: "EventBroker", model_store: "ModelStore") -> None:
        self.task = task
        self.broker = broker
        self.model_store = model_store
        self.rng = np.random.default_rng(abs(hash(task.task_id)) % (2**32))
        seed = abs(hash((task.task_id, task.dataset_id))) % (2**32)
        partition = dataset_registry.build_federated_partition(
            dataset_id=task.dataset_id,
            institutions=task.institutions,
            seed=seed,
        )
        self.task.feature_names = list(partition.meta.feature_names)
        self.task.scaler = partition.scaler
        self.task.client_sizes = partition.client_sizes
        self.n_features = partition.eval_x.shape[1]
        self.lr = 0.12
        self.dp_noise_std = 0.012
        self.encryptor = SimulatedHomomorphicEncryptor(self.rng)
        self.global_weights = self.rng.normal(loc=0.0, scale=0.08, size=self.n_features)
        self.client_data = partition.client_data
        self.eval_x = partition.eval_x
        self.eval_y = partition.eval_y
        self.dataset_meta = partition.meta

    def _local_train(self, x: np.ndarray, y: np.ndarray, global_weights: np.ndarray) -> np.ndarray:
        if len(y) == 0:
            return global_weights.copy()
        local_w = global_weights.copy()
        logits = x @ local_w
        probs = sigmoid(logits)
        grad = (x.T @ (probs - y)) / len(y)
        local_w = local_w - self.lr * grad
        return local_w

    def _accuracy(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        y_pred = (y_prob >= 0.5).astype(float)
        return float((y_pred == y_true).mean())

    async def run(self) -> None:
        self.task.status = "running"
        await self.broker.publish(self.task.task_id, {"event": "started"})
        # Allow WebSocket clients to connect before the first round.
        await asyncio.sleep(1.0)

        for round_idx in range(1, self.task.rounds + 1):
            encrypted_params: list[np.ndarray] = []
            masks: list[np.ndarray] = []

            for institution in self.task.institutions:
                x, y = self.client_data[institution]
                local_weights = self._local_train(x, y, self.global_weights)
                encrypted, mask = self.encryptor.encrypt(local_weights)
                encrypted_params.append(encrypted)
                masks.append(mask)

            encrypted_avg = np.mean(encrypted_params, axis=0)
            mask_avg = np.mean(masks, axis=0)
            fedavg_weights = encrypted_avg - mask_avg

            # Differential privacy simulation: add Gaussian noise after secure aggregation.
            dp_noise = self.rng.normal(loc=0.0, scale=self.dp_noise_std, size=fedavg_weights.shape)
            self.global_weights = fedavg_weights + dp_noise

            eval_probs = sigmoid(self.eval_x @ self.global_weights)
            loss = binary_cross_entropy(self.eval_y, eval_probs)
            auc = auc_score(self.eval_y, eval_probs)

            round_result = {
                "event": "round",
                "round": round_idx,
                "loss": float(loss),
                "auc": float(auc),
                "institutions": len(self.task.institutions),
                "dataset_id": self.task.dataset_id,
                "dataset_name": self.dataset_meta.name,
                "encryption": "simulated_homomorphic",
                "privacy": "simulated_dp_noise",
            }
            self.task.result_history.append(round_result)
            await self.broker.publish(self.task.task_id, round_result)
            await asyncio.sleep(0.6)

        final_eval_probs = sigmoid(self.eval_x @ self.global_weights)
        final_auc = auc_score(self.eval_y, final_eval_probs)
        final_acc = self._accuracy(self.eval_y, final_eval_probs)
        self.model_store.save_model_from_task(
            task=self.task,
            weights=self.global_weights.tolist(),
            auc=final_auc,
            accuracy=final_acc,
            dataset_id=self.task.dataset_id,
            feature_names=self.task.feature_names or [],
            scaler=self.task.scaler,
        )

        self.task.status = "completed"
        await self.broker.publish(self.task.task_id, {"event": "completed"})


class EventBroker:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, task_id: str) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        if task_id not in self._subscribers:
            self._subscribers[task_id] = []
        self._subscribers[task_id].append(queue)
        return queue

    def unsubscribe(self, task_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subscribers = self._subscribers.get(task_id, [])
        if queue in subscribers:
            subscribers.remove(queue)

    async def publish(self, task_id: str, event: dict[str, Any]) -> None:
        subscribers = self._subscribers.get(task_id, [])
        for queue in subscribers:
            await queue.put(event)


class ModelStore:
    def __init__(self, db_path: Path, artifact_dir: Path) -> None:
        self.db_path = db_path
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    task_id TEXT NOT NULL,
                    auc REAL NOT NULL,
                    accuracy REAL NOT NULL,
                    rounds INTEGER NOT NULL,
                    institutions_json TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    note TEXT,
                    artifact_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _next_version(self, conn: sqlite3.Connection, model_name: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS max_version FROM models WHERE model_name = ?",
            (model_name,),
        ).fetchone()
        return int(row["max_version"]) + 1

    def save_model_from_task(
        self,
        task: TaskState,
        weights: list[float],
        auc: float,
        accuracy: float,
        dataset_id: str,
        feature_names: list[str],
        scaler: ScalerParams | None,
        note: str | None = None,
    ) -> int:
        with self._conn() as conn:
            version = self._next_version(conn, task.model)
            now = datetime.now(timezone.utc).isoformat()
            artifact = {
                "task_id": task.task_id,
                "model_name": task.model,
                "version": version,
                "weights": weights,
                "metrics": {"auc": auc, "accuracy": accuracy},
                "dataset_id": dataset_id,
                "feature_names": feature_names,
                "scaler": scaler.to_dict() if scaler else None,
                "created_at": now,
            }
            artifact_path = self.artifact_dir / f"{task.model.replace(' ', '_')}_v{version}.json"
            artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

            cursor = conn.execute(
                """
                INSERT INTO models (
                    model_name, version, task_id, auc, accuracy, rounds, institutions_json,
                    weights_json, note, artifact_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.model,
                    version,
                    task.task_id,
                    float(auc),
                    float(accuracy),
                    task.rounds,
                    json.dumps(task.institutions),
                    json.dumps(weights),
                    note,
                    str(artifact_path),
                    now,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_models(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, model_name, version, auc, accuracy, rounds, institutions_json, task_id, created_at
                FROM models
                ORDER BY id DESC
                """
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "model_name": row["model_name"],
                "version": int(row["version"]),
                "metrics": {"auc": float(row["auc"]), "accuracy": float(row["accuracy"])},
                "rounds": int(row["rounds"]),
                "institutions": json.loads(row["institutions_json"]),
                "task_id": row["task_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_model(self, model_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT id, model_name, version, auc, accuracy, rounds, institutions_json, task_id,
                       weights_json, note, artifact_path, created_at
                FROM models
                WHERE id = ?
                """,
                (model_id,),
            ).fetchone()
        if row is None:
            return None
        model = {
            "id": int(row["id"]),
            "model_name": row["model_name"],
            "version": int(row["version"]),
            "metrics": {"auc": float(row["auc"]), "accuracy": float(row["accuracy"])},
            "rounds": int(row["rounds"]),
            "institutions": json.loads(row["institutions_json"]),
            "task_id": row["task_id"],
            "weights": json.loads(row["weights_json"]),
            "note": row["note"],
            "artifact_path": row["artifact_path"],
            "created_at": row["created_at"],
        }
        return self._enrich_from_artifact(model)

    def _enrich_from_artifact(self, model: dict[str, Any]) -> dict[str, Any]:
        artifact_path = Path(model["artifact_path"])
        if artifact_path.exists():
            try:
                artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
                model["dataset_id"] = artifact.get("dataset_id")
                model["feature_names"] = artifact.get("feature_names", [])
                model["scaler"] = artifact.get("scaler")
            except json.JSONDecodeError:
                pass
        if not model.get("feature_names"):
            inferred = feature_names_for_dim(len(model["weights"]))
            model["feature_names"] = inferred or []
        return model

    def list_versions(self, model_name: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, version, auc, accuracy, created_at, task_id
                FROM models
                WHERE model_name = ?
                ORDER BY version DESC
                """,
                (model_name,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "version": int(row["version"]),
                "metrics": {"auc": float(row["auc"]), "accuracy": float(row["accuracy"])},
                "task_id": row["task_id"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def create_new_version_from_existing(self, source_model_id: int, note: str | None = None) -> dict[str, Any]:
        source = self.get_model(source_model_id)
        if source is None:
            raise ValueError("Source model does not exist.")

        task_stub = TaskState(
            task_id=source["task_id"],
            institutions=source["institutions"],
            model=source["model_name"],
            rounds=source["rounds"],
            status="completed",
        )
        scaler = None
        if source.get("scaler"):
            scaler = ScalerParams.from_dict(source["scaler"])
        new_id = self.save_model_from_task(
            task=task_stub,
            weights=source["weights"],
            auc=source["metrics"]["auc"],
            accuracy=source["metrics"]["accuracy"],
            dataset_id=source.get("dataset_id") or DEFAULT_DATASET_ID,
            feature_names=source.get("feature_names") or [],
            scaler=scaler,
            note=note or f"Cloned from model id={source_model_id}",
        )
        model = self.get_model(new_id)
        if model is None:
            raise ValueError("New model version creation failed.")
        return model


app = FastAPI(title="Federated Learning Task Module")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

tasks: dict[str, TaskState] = {}
event_broker = EventBroker()
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
GUIDE_PATH = Path(__file__).resolve().parent.parent / "frontend" / "guide.html"
DB_PATH = Path(__file__).resolve().parent / "models.db"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
model_store = ModelStore(DB_PATH, ARTIFACT_DIR)


@app.on_event("startup")
async def on_startup() -> None:
    model_store.init()
    try:
        dataset_registry.load_all()
    except Exception as exc:
        print(f"[warn] Financial datasets preload failed: {exc}")


@app.get("/")
async def frontend() -> FileResponse:
    return FileResponse(FRONTEND_PATH)


@app.get("/guide")
async def usage_guide() -> FileResponse:
    return FileResponse(GUIDE_PATH)


@app.get("/api/institutions")
async def list_institutions() -> dict[str, list[str]]:
    return {"institutions": SUPPORTED_INSTITUTIONS}


@app.get("/api/datasets")
async def list_datasets() -> dict[str, Any]:
    try:
        return {"datasets": dataset_registry.list_datasets()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load datasets: {exc}") from exc


@app.get("/api/datasets/{dataset_id}")
async def get_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        return dataset_registry.describe(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load dataset: {exc}") from exc


@app.get("/api/datasets/{dataset_id}/sample")
async def get_dataset_sample(dataset_id: str) -> dict[str, Any]:
    try:
        return dataset_registry.sample_row(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to sample dataset: {exc}") from exc


@app.get("/api/datasets/{dataset_id}/sample-csv")
async def download_dataset_sample_csv(dataset_id: str) -> Response:
    """Download demo CSV rows sliced from the public dataset (for batch predict)."""
    if dataset_id not in dataset_registry.DATASET_IDS:
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    try:
        content = dataset_registry.build_sample_csv(dataset_id, n_rows=10)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to build sample CSV: {exc}") from exc
    filename = f"{dataset_id}_predict_demo.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/tasks")
async def create_task(payload: CreateTaskRequest) -> dict[str, Any]:
    if payload.model != "Logistic Regression":
        raise HTTPException(status_code=400, detail="Only Logistic Regression is supported.")

    unknown = [inst for inst in payload.institutions if inst not in SUPPORTED_INSTITUTIONS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown institutions: {unknown}")

    if payload.dataset_id not in dataset_registry.DATASET_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown dataset. Choose from: {list(dataset_registry.DATASET_IDS)}",
        )

    try:
        meta = dataset_registry.describe(payload.dataset_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Dataset unavailable: {exc}") from exc

    task_id = str(uuid.uuid4())
    task = TaskState(
        task_id=task_id,
        institutions=payload.institutions,
        model=payload.model,
        rounds=payload.rounds,
        dataset_id=payload.dataset_id,
    )
    tasks[task_id] = task
    return {
        "task_id": task.task_id,
        "status": task.status,
        "institutions": task.institutions,
        "model": task.model,
        "rounds": task.rounds,
        "dataset_id": task.dataset_id,
        "dataset_name": meta["name"],
        "n_features": meta["n_features"],
    }


async def _run_trainer_safe(trainer: FederatedTrainer) -> None:
    try:
        await trainer.run()
    except Exception as exc:
        trainer.task.status = "failed"
        err = {"event": "error", "message": str(exc)}
        trainer.task.result_history.append(err)
        await event_broker.publish(trainer.task.task_id, err)


@app.post("/api/tasks/{task_id}/start")
async def start_task(task_id: str) -> dict[str, str]:
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    if task.status in {"running", "completed"}:
        raise HTTPException(status_code=400, detail=f"Task is already {task.status}.")

    try:
        trainer = FederatedTrainer(task=task, broker=event_broker, model_store=model_store)
    except Exception as exc:
        task.status = "failed"
        raise HTTPException(status_code=503, detail=f"Training init failed: {exc}") from exc

    asyncio.create_task(_run_trainer_safe(trainer))
    return {"task_id": task.task_id, "status": "running"}


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    task = tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {
        "task_id": task.task_id,
        "status": task.status,
        "institutions": task.institutions,
        "model": task.model,
        "rounds": task.rounds,
        "dataset_id": task.dataset_id,
        "feature_names": task.feature_names,
        "client_sizes": task.client_sizes,
        "history": task.result_history,
    }


@app.get("/api/models")
async def list_models() -> dict[str, list[dict[str, Any]]]:
    return {"models": model_store.list_models()}


@app.get("/api/models/{model_id}")
async def get_model(model_id: int) -> dict[str, Any]:
    model = model_store.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    return model


@app.get("/api/models/{model_id}/metrics")
async def get_model_metrics(model_id: int) -> dict[str, Any]:
    model = model_store.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")
    return {
        "model_id": model["id"],
        "model_name": model["model_name"],
        "version": model["version"],
        "metrics": model["metrics"],
    }


@app.get("/api/models/{model_name}/versions")
async def get_model_versions(model_name: str) -> dict[str, Any]:
    versions = model_store.list_versions(model_name)
    return {"model_name": model_name, "versions": versions}


@app.post("/api/models/versions")
async def create_model_version(payload: CreateModelVersionRequest) -> dict[str, Any]:
    try:
        model = model_store.create_new_version_from_existing(
            source_model_id=payload.source_model_id,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return model


@app.get("/api/models/{model_id}/download")
async def download_model(model_id: int) -> FileResponse:
    model = model_store.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    artifact_path = Path(model["artifact_path"])
    if not artifact_path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    filename = f"{model['model_name'].replace(' ', '_')}_v{model['version']}.json"
    return FileResponse(artifact_path, media_type="application/json", filename=filename)


def predict_scores(weights: list[float], features: np.ndarray) -> np.ndarray:
    weight_vec = np.array(weights, dtype=float)
    return sigmoid(features @ weight_vec)


def _prepare_features(model: dict[str, Any], raw_features: np.ndarray) -> np.ndarray:
    if raw_features.ndim == 1:
        raw_features = raw_features.reshape(1, -1)
    if raw_features.shape[1] != len(model["weights"]):
        raise HTTPException(status_code=400, detail="Feature dimension does not match model.")
    scaler_data = model.get("scaler")
    if scaler_data:
        scaler = ScalerParams.from_dict(scaler_data)
        return scaler.transform(raw_features)
    return raw_features


@app.post("/api/predict/single")
async def predict_single(payload: SinglePredictRequest) -> dict[str, Any]:
    model = model_store.get_model(payload.model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    raw = np.array(payload.features, dtype=float)
    x = _prepare_features(model, raw)
    risk_score = float(predict_scores(model["weights"], x)[0])
    return {
        "model_id": model["id"],
        "model_name": model["model_name"],
        "version": model["version"],
        "dataset_id": model.get("dataset_id"),
        "risk_score": risk_score,
        "risk_level": "high" if risk_score >= 0.5 else "low",
    }


@app.post("/api/predict/batch")
async def predict_batch(
    model_id: int = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    model = model_store.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Model not found.")

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV file is supported.")

    content = await file.read()
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    if reader.fieldnames is None:
        raise HTTPException(status_code=400, detail="CSV has no header.")

    header_map = {name.strip(): name for name in reader.fieldnames if name}
    stripped_headers = list(header_map.keys())

    feature_names: list[str] = model.get("feature_names") or []
    if not feature_names:
        feature_names = feature_names_for_dim(len(model["weights"])) or [
            f"f{i}" for i in range(1, len(model["weights"]) + 1)
        ]

    missing_cols = [col for col in feature_names if col not in stripped_headers]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=(
                f"CSV 缺少列: {missing_cols}。"
                f"需要 {len(feature_names)} 列，表头示例: {feature_names[:5]}..."
                f"（数据集 {model.get('dataset_id') or '未知'}，请用「下载示例 CSV」）"
            ),
        )

    rows: list[dict[str, Any]] = []
    feature_matrix: list[list[float]] = []
    for idx, row in enumerate(reader, start=1):
        try:
            features = [float(row[header_map[col]].strip()) for col in feature_names]
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=f"Row {idx} has invalid numeric values.") from exc
        feature_matrix.append(features)
        rows.append({"row_index": idx})

    if not feature_matrix:
        raise HTTPException(status_code=400, detail="CSV contains no data rows.")

    raw_x = np.array(feature_matrix, dtype=float)
    x = _prepare_features(model, raw_x)
    scores = predict_scores(model["weights"], x)
    results = []
    for item, score in zip(rows, scores):
        risk = float(score)
        results.append(
            {
                "row_index": item["row_index"],
                "risk_score": risk,
                "risk_level": "high" if risk >= 0.5 else "low",
            }
        )

    return {
        "model_id": model["id"],
        "model_name": model["model_name"],
        "version": model["version"],
        "dataset_id": model.get("dataset_id"),
        "feature_columns": feature_names,
        "count": len(results),
        "results": results,
    }


@app.websocket("/ws/tasks/{task_id}")
async def task_updates(ws: WebSocket, task_id: str) -> None:
    if task_id not in tasks:
        await ws.close(code=1008)
        return

    await ws.accept()
    queue = event_broker.subscribe(task_id)
    try:
        task = tasks[task_id]
        for item in task.result_history:
            await ws.send_json(item)

        while True:
            event = await queue.get()
            await ws.send_json(event)
            if event.get("event") in {"completed", "error"}:
                break
    except WebSocketDisconnect:
        pass
    finally:
        event_broker.unsubscribe(task_id, queue)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
