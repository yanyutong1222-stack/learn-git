"""
Public financial dataset loaders for federated credit-risk learning.

Sources (UCI ML Repository / Statlog):
- German Credit (numeric): personal loan creditworthiness
- Australian Credit Approval: credit card application approval
"""

from __future__ import annotations

import csv
import io
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"

GERMAN_NUMERIC_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data-numeric"
)
AUSTRALIAN_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/australian/australian.dat"
)

# UCI German Credit (numeric) — 24 attributes, label 1=good 2=bad (we map bad -> 1)
GERMAN_FEATURE_NAMES = tuple(
    f"credit_attr_{i}" for i in range(1, 25)
)

# UCI Australian Credit Approval — 14 attributes
AUSTRALIAN_FEATURE_NAMES = (
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "A7",
    "A8",
    "A9",
    "A10",
    "A11",
    "A12",
    "A13",
    "A14",
)


@dataclass(frozen=True)
class DatasetMeta:
    id: str
    name: str
    description: str
    source: str
    citation: str
    feature_names: tuple[str, ...]
    target_name: str
    n_samples: int
    positive_rate: float
    domain: str = "finance"


@dataclass
class ScalerParams:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "ScalerParams":
        return cls(mean=np.array(data["mean"], dtype=float), std=np.array(data["std"], dtype=float))


@dataclass
class FederatedPartition:
    client_data: dict[str, tuple[np.ndarray, np.ndarray]]
    eval_x: np.ndarray
    eval_y: np.ndarray
    scaler: ScalerParams
    meta: DatasetMeta
    client_sizes: dict[str, int]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "FederatedCreditRisk/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        dest.write_bytes(resp.read())


def _load_german_credit() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    cache = DATA_DIR / "german_credit_numeric.data"
    if not cache.exists():
        _download(GERMAN_NUMERIC_URL, cache)

    rows_x: list[list[float]] = []
    rows_y: list[float] = []
    for line in cache.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) != 25:
            continue
        feats = [float(p) for p in parts[:24]]
        label_raw = int(float(parts[24]))
        # 1 = good credit, 2 = bad credit -> risk label 1 = default/bad
        rows_x.append(feats)
        rows_y.append(1.0 if label_raw == 2 else 0.0)

    return np.array(rows_x, dtype=float), np.array(rows_y, dtype=float), GERMAN_FEATURE_NAMES


def _load_australian_credit() -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    cache = DATA_DIR / "australian_credit.dat"
    if not cache.exists():
        _download(AUSTRALIAN_URL, cache)

    rows_x: list[list[float]] = []
    rows_y: list[float] = []
    for line in cache.read_text(encoding="utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) != 15:
            continue
        feats = [float(p) for p in parts[:14]]
        label_raw = int(float(parts[14]))
        # UCI: 0 = rejected (higher risk), 1 = approved
        rows_x.append(feats)
        rows_y.append(1.0 if label_raw == 0 else 0.0)

    return np.array(rows_x, dtype=float), np.array(rows_y, dtype=float), AUSTRALIAN_FEATURE_NAMES


def _fit_scaler(x: np.ndarray) -> ScalerParams:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return ScalerParams(mean=mean, std=std)


def _stratified_holdout(
    x: np.ndarray,
    y: np.ndarray,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for label in (0.0, 1.0):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n_test = max(1, int(len(idx) * test_ratio))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    train_idx_arr = np.array(train_idx, dtype=int)
    test_idx_arr = np.array(test_idx, dtype=int)
    rng.shuffle(train_idx_arr)
    return x[train_idx_arr], y[train_idx_arr], x[test_idx_arr], y[test_idx_arr]


def _partition_non_iid(
    x: np.ndarray,
    y: np.ndarray,
    institutions: list[str],
    seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Label + credit-amount skew across banks (non-IID)."""
    rng = np.random.default_rng(seed)
    amount_col = 0 if x.shape[1] < 2 else min(4, x.shape[1] - 1)
    order = np.lexsort((x[:, amount_col], y))
    shuffled_blocks: list[np.ndarray] = []
    for label in (0.0, 1.0):
        block = order[y[order] == label]
        rng.shuffle(block)
        shuffled_blocks.append(block)
    ordered = np.concatenate(shuffled_blocks)
    shards = np.array_split(ordered, len(institutions))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for inst, idx in zip(institutions, shards):
        if len(idx) == 0:
            out[inst] = (np.empty((0, x.shape[1])), np.empty(0))
        else:
            out[inst] = (x[idx], y[idx])
    return out


class DatasetRegistry:
    DATASET_IDS = ("german_credit", "australian_credit")

    def __init__(self) -> None:
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, tuple[str, ...], DatasetMeta]] = {}

    def load_all(self) -> None:
        for dataset_id in self.DATASET_IDS:
            self.describe(dataset_id)

    def _loaders(self, dataset_id: str):
        if dataset_id == "german_credit":
            return _load_german_credit, self._meta_german
        if dataset_id == "australian_credit":
            return _load_australian_credit, self._meta_australian
        raise KeyError(f"Unknown dataset: {dataset_id}")

    def _meta_german(self, x: np.ndarray, y: np.ndarray, features: tuple[str, ...]) -> DatasetMeta:
        return DatasetMeta(
            id="german_credit",
            name="German Credit (Statlog)",
            description="德国信贷违约风险数据（UCI 数值版），用于个人信贷违约/不良分类。",
            source="UCI ML Repository — Statlog (German Credit Data)",
            citation="Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository.",
            feature_names=features,
            target_name="credit_risk_bad",
            n_samples=int(len(y)),
            positive_rate=float(y.mean()),
        )

    def _meta_australian(self, x: np.ndarray, y: np.ndarray, features: tuple[str, ...]) -> DatasetMeta:
        return DatasetMeta(
            id="australian_credit",
            name="Australian Credit Approval",
            description="澳大利亚信用卡/贷款申请审批数据，标签为是否被拒（高风险代理变量）。",
            source="UCI ML Repository — Statlog (Australian Credit Approval)",
            citation="Quinlan, J. R. (1987). Synthesis of decision trees. Machine Learning.",
            feature_names=features,
            target_name="application_rejected",
            n_samples=int(len(y)),
            positive_rate=float(y.mean()),
        )

    def list_datasets(self) -> list[dict[str, Any]]:
        return [self.describe(dataset_id) for dataset_id in self.DATASET_IDS]

    def describe(self, dataset_id: str) -> dict[str, Any]:
        loader, meta_builder = self._loaders(dataset_id)
        if dataset_id not in self._cache:
            x, y, features = loader()
            meta = meta_builder(x, y, features)
            self._cache[dataset_id] = (x, y, features, meta)
        _, _, _, meta = self._cache[dataset_id]
        return {
            "id": meta.id,
            "name": meta.name,
            "description": meta.description,
            "source": meta.source,
            "citation": meta.citation,
            "domain": meta.domain,
            "feature_names": list(meta.feature_names),
            "target_name": meta.target_name,
            "n_samples": meta.n_samples,
            "positive_rate": round(meta.positive_rate, 4),
            "n_features": len(meta.feature_names),
        }

    def sample_row(self, dataset_id: str) -> dict[str, Any]:
        x, y, features, meta = self.get_raw(dataset_id)
        idx = len(y) // 2
        return {
            "dataset_id": meta.id,
            "feature_names": list(features),
            "features": {name: float(x[idx, j]) for j, name in enumerate(features)},
            "label": float(y[idx]),
        }

    def get_raw(self, dataset_id: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], DatasetMeta]:
        self.describe(dataset_id)
        return self._cache[dataset_id]

    def build_sample_csv(self, dataset_id: str, n_rows: int = 8) -> str:
        """CSV for batch prediction demo (features only, no label)."""
        x, _, features, _ = self.get_raw(dataset_id)
        rng = np.random.default_rng(42)
        n = min(n_rows, len(x))
        indices = rng.choice(len(x), size=n, replace=False)
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(features)
        for idx in indices:
            writer.writerow([f"{x[idx, j]:.6g}" for j in range(x.shape[1])])
        return buffer.getvalue()

    def build_federated_partition(
        self,
        dataset_id: str,
        institutions: list[str],
        seed: int,
        test_ratio: float = 0.2,
    ) -> FederatedPartition:
        x, y, _, meta = self.get_raw(dataset_id)
        x_train, y_train, x_test, y_test = _stratified_holdout(x, y, test_ratio=test_ratio, seed=seed)
        scaler = _fit_scaler(x_train)
        x_train_n = scaler.transform(x_train)
        x_test_n = scaler.transform(x_test)
        client_raw = _partition_non_iid(x_train_n, y_train, institutions, seed=seed + 17)
        client_data = {k: (vx, vy) for k, (vx, vy) in client_raw.items()}
        client_sizes = {k: int(len(vy)) for k, (_, vy) in client_data.items()}
        return FederatedPartition(
            client_data=client_data,
            eval_x=x_test_n,
            eval_y=y_test,
            scaler=scaler,
            meta=meta,
            client_sizes=client_sizes,
        )


dataset_registry = DatasetRegistry()


def feature_names_for_dim(n_features: int) -> list[str] | None:
    if n_features == len(GERMAN_FEATURE_NAMES):
        return list(GERMAN_FEATURE_NAMES)
    if n_features == len(AUSTRALIAN_FEATURE_NAMES):
        return list(AUSTRALIAN_FEATURE_NAMES)
    return None
