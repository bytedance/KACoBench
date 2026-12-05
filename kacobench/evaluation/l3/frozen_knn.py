# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Label-isolated primitive embedding carrier and trusted kNN reducer."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence
from kacobench.evaluation.l3.frozen_io import parse_jsonl, require_object_rows


class FrozenKNNError(ValueError):
    pass


@dataclass(frozen=True)
class TrustedLabels:
    sample_ids: tuple[str, ...]
    labels: tuple[int, ...]


def process_exaone_path_patch(image: Any) -> Any:
    """Freeze the minimum tile contract exercised by the official checkpoint smoke."""

    import numpy as np
    import torch
    from PIL import Image

    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy()).unsqueeze(0)


def _jsonl(path: Path, *, rows: int) -> list[dict[str, Any]]:
    return require_object_rows(
        parse_jsonl(path.read_bytes()),
        rows,
        FrozenKNNError("frozen kNN leaf row count/schema differs"),
    )


def dna_to_kmers(sequence: str, *, k: int = 3) -> str:
    if (
        type(sequence) is not str
        or type(k) is not int
        or k < 1
        or len(sequence) < k
        or set(sequence) - set("ACGT")
    ):
        raise FrozenKNNError("DNA k-mer input differs")
    return " ".join(
        sequence[index : index + k] for index in range(len(sequence) - k + 1)
    )


def _carrier(state: TrustedLabels, payload: bytes) -> list[list[float]]:
    rows = json.loads(payload)
    if type(rows) is not list or len(rows) != len(state.sample_ids):
        raise FrozenKNNError("embedding carrier cardinality differs")
    result = []
    dimension = None
    for sample_id, row in zip(state.sample_ids, rows, strict=True):
        if (
            type(row) is not dict
            or set(row) != {"sample_id", "embedding"}
            or row["sample_id"] != sample_id
        ):
            raise FrozenKNNError("embedding carrier schema/identity differs")
        vector = row["embedding"]
        if (
            type(vector) is not list
            or not vector
            or any(
                type(x) not in {int, float} or not math.isfinite(float(x))
                for x in vector
            )
        ):
            raise FrozenKNNError("embedding carrier vector differs")
        dimension = len(vector) if dimension is None else dimension
        if len(vector) != dimension:
            raise FrozenKNNError("embedding carrier dimensions differ")
        result.append([float(x) for x in vector])
    return result


def trusted_knn_accuracy(
    bank_state: TrustedLabels,
    bank_carrier: bytes,
    test_state: TrustedLabels,
    test_carrier: bytes,
    *,
    k: int = 20,
    temperature: float = 0.07,
) -> dict[str, Any]:
    """DINOv2 benchmark-style cosine kNN weighted voting."""

    bank = _carrier(bank_state, bank_carrier)
    test = _carrier(test_state, test_carrier)
    if (
        type(k) is not int
        or not 1 <= k <= len(bank)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise FrozenKNNError("kNN hyperparameters differ")
    predictions = _knn_predictions(bank_state, bank, test, k=k, temperature=temperature)
    correct = sum(
        int(prediction == gold)
        for prediction, gold in zip(predictions, test_state.labels, strict=True)
    )
    return {
        "metric": "knn_top1_accuracy",
        "score": correct / len(test),
        "correct": correct,
        "count": len(test),
        "k": k,
        "temperature": temperature,
    }


def _knn_predictions(
    bank_state: TrustedLabels,
    bank: Sequence[Sequence[float]],
    test: Sequence[Sequence[float]],
    *,
    k: int,
    temperature: float,
) -> list[int]:
    dimension = len(bank[0]) if bank else 0
    work = len(bank) * len(test) * dimension
    if work >= 10_000_000:
        try:
            return _knn_predictions_matrix(
                bank_state, bank, test, k=k, temperature=temperature
            )
        except (ImportError, RuntimeError):
            # The trusted reducer remains usable in torch-free environments;
            # small/unit panels continue through the exact scalar path below.
            pass
    predictions: list[int] = []
    for vector in test:
        similarities = [
            (math.fsum(a * b for a, b in zip(vector, other, strict=True)), label)
            for other, label in zip(bank, bank_state.labels, strict=True)
        ]
        neighbors = sorted(similarities, key=lambda row: (-row[0], row[1]))[:k]
        maximum = neighbors[0][0]
        votes: dict[int, float] = {}
        for similarity, label in neighbors:
            votes[label] = votes.get(label, 0.0) + math.exp(
                (similarity - maximum) / temperature
            )
        prediction = min(votes, key=lambda label: (-votes[label], label))
        predictions.append(prediction)
    return predictions


def _knn_predictions_matrix(
    bank_state: TrustedLabels,
    bank: Sequence[Sequence[float]],
    test: Sequence[Sequence[float]],
    *,
    k: int,
    temperature: float,
) -> list[int]:
    """Chunked trusted kNN with the same score/label tie order as the scalar path.

    The formal DNA panel requires more than 100 billion scalar multiply-adds.
    This is non-model metric aggregation, so execute it as a bounded matrix
    reduction instead of a Python triple loop.  Bank rows are first stably
    ordered by label; a stable descending similarity sort therefore preserves
    the frozen ``(-similarity, label)`` neighbor order for exact ties.
    """

    import torch

    if not bank or not test:
        return []
    dimension = len(bank[0])
    if (
        dimension < 1
        or any(len(row) != dimension for row in bank)
        or any(len(row) != dimension for row in test)
    ):
        raise FrozenKNNError("embedding dimensions differ")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank_tensor = torch.tensor(bank, dtype=torch.float32, device=device)
    labels = torch.tensor(bank_state.labels, dtype=torch.long, device=device)
    label_order = torch.argsort(labels, stable=True)
    bank_tensor = bank_tensor.index_select(0, label_order)
    labels = labels.index_select(0, label_order)
    class_count = int(labels.max().item()) + 1
    if class_count < 1:
        raise FrozenKNNError("kNN labels differ")
    chunk_size = 128 if device.type == "cuda" else 32
    predictions: list[int] = []
    previous_tf32 = None
    if device.type == "cuda":
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, len(test), chunk_size):
            current = torch.tensor(
                test[start : start + chunk_size], dtype=torch.float32, device=device
            )
            similarities = current @ bank_tensor.transpose(0, 1)
            ordered = torch.argsort(similarities, dim=1, descending=True, stable=True)[
                :, :k
            ]
            neighbor_scores = similarities.gather(1, ordered)
            neighbor_labels = labels[ordered]
            maximum = neighbor_scores[:, :1]
            weights = torch.exp((neighbor_scores - maximum) / float(temperature))
            votes = torch.zeros(
                (current.shape[0], class_count), dtype=weights.dtype, device=device
            )
            votes.scatter_add_(1, neighbor_labels, weights)
            predictions.extend(
                int(value) for value in votes.argmax(dim=1).cpu().tolist()
            )
    finally:
        if previous_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return predictions


def trusted_knn_mcc(
    bank_state: TrustedLabels,
    bank_carrier: bytes,
    test_state: TrustedLabels,
    test_carrier: bytes,
    *,
    k: int = 20,
    temperature: float = 0.07,
) -> dict[str, Any]:
    bank = _carrier(bank_state, bank_carrier)
    test = _carrier(test_state, test_carrier)
    if type(k) is not int or not 1 <= k <= len(bank) or temperature <= 0:
        raise FrozenKNNError("kNN MCC hyperparameters differ")
    predictions = _knn_predictions(bank_state, bank, test, k=k, temperature=temperature)
    tp = sum(
        p == 1 and y == 1 for p, y in zip(predictions, test_state.labels, strict=True)
    )
    tn = sum(
        p == 0 and y == 0 for p, y in zip(predictions, test_state.labels, strict=True)
    )
    fp = sum(
        p == 1 and y == 0 for p, y in zip(predictions, test_state.labels, strict=True)
    )
    fn = sum(
        p == 0 and y == 1 for p, y in zip(predictions, test_state.labels, strict=True)
    )
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    score = 0.0 if denominator == 0 else (tp * tn - fp * fn) / denominator
    return {
        "metric": "matthews_correlation_coefficient",
        "score": score,
        "count": len(test),
        "k": k,
        "temperature": temperature,
    }


def trusted_knn_auroc(
    bank_state: TrustedLabels,
    bank_carrier: bytes,
    test_state: TrustedLabels,
    test_carrier: bytes,
    *,
    k: int = 20,
    temperature: float = 0.07,
) -> dict[str, Any]:
    bank = _carrier(bank_state, bank_carrier)
    test = _carrier(test_state, test_carrier)
    if set(bank_state.labels) - {0, 1} or set(test_state.labels) - {0, 1}:
        raise FrozenKNNError("AUROC requires binary trusted labels")
    if (
        type(k) is not int
        or not 1 <= k <= len(bank)
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise FrozenKNNError("kNN AUROC hyperparameters differ")
    scores: list[float] = []
    for vector in test:
        similarities = [
            (math.fsum(a * b for a, b in zip(vector, other, strict=True)), label)
            for other, label in zip(bank, bank_state.labels, strict=True)
        ]
        neighbors = sorted(similarities, key=lambda row: (-row[0], row[1]))[:k]
        maximum = neighbors[0][0]
        weights = [
            (math.exp((similarity - maximum) / temperature), label)
            for similarity, label in neighbors
        ]
        total = math.fsum(weight for weight, _ in weights)
        scores.append(
            math.fsum(weight for weight, label in weights if label == 1) / total
        )
    positives = sum(test_state.labels)
    negatives = len(test_state.labels) - positives
    if positives == 0 or negatives == 0:
        raise FrozenKNNError("AUROC requires both trusted classes")
    concordant = 0.0
    for positive in (
        score
        for score, label in zip(scores, test_state.labels, strict=True)
        if label == 1
    ):
        for negative in (
            score
            for score, label in zip(scores, test_state.labels, strict=True)
            if label == 0
        ):
            concordant += (
                1.0 if positive > negative else 0.5 if positive == negative else 0.0
            )
    return {
        "metric": "auroc",
        "score": concordant / (positives * negatives),
        "count": len(test),
        "k": k,
        "temperature": temperature,
    }


__all__ = [
    "FrozenKNNError",
    "TrustedLabels",
    "process_exaone_path_patch",
    "dna_to_kmers",
    "trusted_knn_accuracy",
    "trusted_knn_mcc",
    "trusted_knn_auroc",
]
