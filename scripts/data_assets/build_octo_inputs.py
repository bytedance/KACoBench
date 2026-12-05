#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Author the Git-external R1 Octo/BridgeData tensor panels.

This script intentionally imports the pinned Octo v0.1.0 data pipeline instead
of reimplementing BridgeData standardization, history chunking, normalization,
or image resizing.  It writes public, tensor-only NPZ files plus a selection
record; reference model outputs are produced separately on a GPU by
``build_octo_references.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

import numpy as np
from kacobench.data_assets.manifest import validate_source_archive


TRAIN_TFRECORD_SHA256 = (
    "4f0f6f6b88eb11bff02c85aa9df3825162d3be3945df67f731970044b07e6266"
)
VAL_TFRECORD_SHA256 = "addc99e66a9f0c350d99ebe40a4d8b6bb111b6f7ec39ce1dc83975fa2829183d"
DATASET_INFO_SHA256 = "e6ed1cc7d1f8f9247c60166b5513c4236547b2c56cb92d5cbc2de447f383f7d4"
FEATURES_SHA256 = "5a2532b28d82babaf02491d6e2709cf5813548f3f122b2341341193a5250028e"
DLIMP_REVISION = "d08da3852c149548aaa8551186d619d87375df08"
OCTO_SOURCE_COMMIT = "37951e4e6d708fd76374f6e09e716763fe2673b1"
CHECKPOINT_REVISION = "39d6c88fdbbcf6f841481a7d732f68c612d04609"
DOMAIN = "kaco-r1-octo-bridge-action-fidelity-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hash_value(digest: Any, value: Any) -> None:
    if isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value):
            encoded = str(key).encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "little"))
            digest.update(encoded)
            _hash_value(digest, value[key])
        digest.update(b"}")
        return
    array = np.asarray(value)
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    if array.dtype.kind in "OUS":
        for item in array.reshape(-1).tolist():
            if isinstance(item, bytes):
                encoded = item
            else:
                encoded = str(item).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    else:
        digest.update(np.ascontiguousarray(array).tobytes())


def episode_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    metadata = raw["episode_metadata"]
    file_path = metadata["file_path"].numpy().decode("utf-8")
    episode_id = int(metadata["episode_id"].numpy())
    identity = f"{file_path}#{episode_id}"
    digest = hashlib.sha256()
    instructions: set[str] = set()
    steps = 0
    for step in raw["steps"]:
        native = {
            key: (
                {subkey: subvalue.numpy() for subkey, subvalue in value.items()}
                if isinstance(value, Mapping)
                else value.numpy()
            )
            for key, value in step.items()
        }
        _hash_value(digest, native)
        instructions.add(native["language_instruction"].decode("utf-8"))
        steps += 1
    if len(instructions) != 1 or not next(iter(instructions)):
        raise RuntimeError(f"episode {identity} does not have one nonempty instruction")
    return {
        "identity": identity,
        "content_sha256": digest.hexdigest(),
        "instruction": next(iter(instructions)),
        "raw_steps": steps,
    }


def read_raw_split(builder: Any, split: str) -> list[dict[str, Any]]:
    dataset = builder.as_dataset(split=split, shuffle_files=False)
    return [episode_record(episode) for episode in dataset]


def stable_key(*parts: object) -> str:
    payload = "\x1f".join([DOMAIN, *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def freeze_episode_split(
    episodes: Iterable[dict[str, Any]],
) -> tuple[dict[str, int], set[str], set[str]]:
    by_instruction: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        by_instruction[episode["instruction"]].append(episode)
    if len(by_instruction) != 4:
        raise RuntimeError(
            f"expected four instruction classes, found {len(by_instruction)}"
        )
    class_by_instruction = {
        instruction: index for index, instruction in enumerate(sorted(by_instruction))
    }
    counts = Counter({key: len(value) for key, value in by_instruction.items()})
    largest_count = max(counts.values())
    largest = [key for key, count in counts.items() if count == largest_count]
    if len(largest) != 1:
        raise RuntimeError("the extra fixture episode has no unique largest class")

    fixture: set[str] = set()
    for instruction, members in by_instruction.items():
        ordered = sorted(
            members, key=lambda row: stable_key("episode", instruction, row["identity"])
        )
        fixture.add(ordered[0]["identity"])
        if instruction == largest[0]:
            fixture.add(ordered[1]["identity"])
    all_ids = {episode["identity"] for episode in episodes}
    scoring = all_ids - fixture
    if len(scoring) != 20 or len(fixture) != 5 or scoring & fixture:
        raise RuntimeError("R1 episode partition is not exactly 20 scoring / 5 fixture")
    return class_by_instruction, scoring, fixture


def transformed_episodes(
    *, data_root: Path, checkpoint_dir: Path, raw_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    import tensorflow as tf
    from octo.data.dataset import (
        apply_frame_transforms,
        apply_trajectory_transforms,
        make_dataset_from_rlds,
    )
    from octo.data.oxe import make_oxe_dataset_kwargs

    statistics = json.loads((checkpoint_dir / "dataset_statistics.json").read_text())[
        "bridge_dataset"
    ]
    kwargs = make_oxe_dataset_kwargs(
        "bridge_dataset",
        str(data_root),
        load_camera_views=("primary", "wrist"),
        load_depth=False,
        load_proprio=True,
        load_language=True,
    )
    dataset, _ = make_dataset_from_rlds(
        **kwargs,
        train=True,
        shuffle=False,
        dataset_statistics=statistics,
        num_parallel_reads=1,
        num_parallel_calls=1,
    )
    dataset = apply_trajectory_transforms(
        dataset,
        train=False,
        window_size=2,
        future_action_window_size=3,
        num_parallel_calls=1,
    )
    dataset = apply_frame_transforms(
        dataset,
        train=False,
        resize_size={"primary": (256, 256), "wrist": (128, 128)},
        num_parallel_calls=1,
    )
    transformed = list(dataset.as_numpy_iterator())
    if len(transformed) != len(raw_records):
        raise RuntimeError(
            "official transformed trajectory count differs from canonical split"
        )
    output = []
    for raw, trajectory in zip(raw_records, transformed):
        instructions = {
            value.decode("utf-8")
            for value in trajectory["task"]["language_instruction"]
        }
        if instructions != {raw["instruction"]}:
            raise RuntimeError(
                f"transformed language binding differs for {raw['identity']}"
            )
        output.append({"record": raw, "trajectory": trajectory})
    tf.keras.backend.clear_session()
    return output


def select_windows(
    transformed: list[dict[str, Any]],
    *,
    selected_episode_ids: set[str],
    class_by_instruction: Mapping[str, int],
    count_per_class: int,
    panel: str,
) -> list[dict[str, Any]]:
    candidates: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in transformed:
        record = item["record"]
        if record["identity"] not in selected_episode_ids:
            continue
        class_index = class_by_instruction[record["instruction"]]
        trajectory = item["trajectory"]
        timesteps = trajectory["observation"]["timestep"][:, -1]
        for row_index, timestep in enumerate(timesteps.tolist()):
            candidates[class_index].append(
                {
                    "episode_identity": record["identity"],
                    "episode_content_sha256": record["content_sha256"],
                    "instruction": record["instruction"],
                    "instruction_class": class_index,
                    "trajectory_row": row_index,
                    "timestep": int(timestep),
                    "trajectory": trajectory,
                }
            )
    selected = []
    for class_index in range(4):
        ordered = sorted(
            candidates[class_index],
            key=lambda row: stable_key(
                "window", panel, class_index, row["episode_identity"], row["timestep"]
            ),
        )
        if len(ordered) < count_per_class:
            raise RuntimeError(f"instruction class {class_index} has too few windows")
        selected.extend(ordered[:count_per_class])
    return selected


def tokenized_tasks(
    instructions: list[str], tokenizer_path: Path
) -> dict[str, np.ndarray]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path), local_files_only=True
    )
    tokens = tokenizer(
        instructions,
        max_length=16,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    return {
        "input_ids": np.asarray(tokens["input_ids"], dtype=np.int32),
        "attention_mask": np.asarray(tokens["attention_mask"], dtype=np.int32),
    }


def write_panel(
    path: Path, rows: list[dict[str, Any]], tokenizer_path: Path
) -> list[dict[str, Any]]:
    tokens = tokenized_tasks([row["instruction"] for row in rows], tokenizer_path)
    count = len(rows)
    arrays: dict[str, np.ndarray] = {
        "sample_index": np.arange(count, dtype=np.int32),
        "instruction_class": np.asarray(
            [row["instruction_class"] for row in rows], dtype=np.int32
        ),
        "task_image_primary": np.zeros((count, 256, 256, 3), dtype=np.uint8),
        "task_image_wrist": np.zeros((count, 128, 128, 3), dtype=np.uint8),
        "task_language_input_ids": tokens["input_ids"],
        "task_language_attention_mask": tokens["attention_mask"],
        "task_pad_image_primary": np.zeros(count, dtype=np.bool_),
        "task_pad_image_wrist": np.zeros(count, dtype=np.bool_),
        "task_pad_language_instruction": np.ones(count, dtype=np.bool_),
        "task_pad_proprio": np.zeros(count, dtype=np.bool_),
        "task_pad_timestep": np.zeros(count, dtype=np.bool_),
    }
    observation_keys = {
        "image_primary": "observation_image_primary",
        "image_wrist": "observation_image_wrist",
        "proprio": "observation_proprio",
        "timestep": "observation_timestep",
        "pad_mask": "observation_pad_mask",
    }
    pad_keys = {
        "image_primary": "observation_pad_image_primary",
        "image_wrist": "observation_pad_image_wrist",
        "proprio": "observation_pad_proprio",
        "timestep": "observation_pad_timestep",
    }
    for source, target in observation_keys.items():
        arrays[target] = np.stack(
            [
                row["trajectory"]["observation"][source][row["trajectory_row"]]
                for row in rows
            ]
        )
    for source, target in pad_keys.items():
        arrays[target] = np.stack(
            [
                row["trajectory"]["observation"]["pad_mask_dict"][source][
                    row["trajectory_row"]
                ]
                for row in rows
            ]
        )
    arrays = {key: np.ascontiguousarray(value) for key, value in arrays.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return [
        {
            key: row[key]
            for key in (
                "episode_identity",
                "episode_content_sha256",
                "instruction",
                "instruction_class",
                "trajectory_row",
                "timestep",
            )
        }
        for row in rows
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--octo-source", type=Path, required=True)
    parser.add_argument("--octo-archive", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.octo_source))
    dataset_version = args.octo_source / "tests/debug_dataset/bridge_dataset/1.0.0"
    identities = {
        dataset_version
        / "bridge_dataset-train.tfrecord-00000-of-00001": TRAIN_TFRECORD_SHA256,
        dataset_version
        / "bridge_dataset-val.tfrecord-00000-of-00001": VAL_TFRECORD_SHA256,
        dataset_version / "dataset_info.json": DATASET_INFO_SHA256,
        dataset_version / "features.json": FEATURES_SHA256,
    }
    validate_source_archive(args.octo_archive, f"octo-{OCTO_SOURCE_COMMIT}")

    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    import tensorflow_datasets as tfds

    builder = tfds.builder(
        "bridge_dataset", data_dir=str(args.octo_source / "tests/debug_dataset")
    )
    train = read_raw_split(builder, "train")
    validation = read_raw_split(builder, "val")
    if len(train) != 25 or len(validation) != 25:
        raise RuntimeError(
            "debug fixture is not exactly 25 train and 25 validation episodes"
        )
    train_by_id = {row["identity"]: row["content_sha256"] for row in train}
    val_by_id = {row["identity"]: row["content_sha256"] for row in validation}
    if len(train_by_id) != 25 or train_by_id != val_by_id:
        raise RuntimeError(
            "train/val do not contain the same 25 unique episode identities"
        )
    if [row["identity"] for row in train] == [row["identity"] for row in validation]:
        raise RuntimeError("debug train/val ordering unexpectedly does not differ")

    class_by_instruction, scoring_ids, fixture_ids = freeze_episode_split(train)
    transformed = transformed_episodes(
        data_root=args.octo_source / "tests/debug_dataset",
        checkpoint_dir=args.checkpoint_dir,
        raw_records=train,
    )
    scoring_rows = select_windows(
        transformed,
        selected_episode_ids=scoring_ids,
        class_by_instruction=class_by_instruction,
        count_per_class=16,
        panel="scoring",
    )
    fixture_rows = select_windows(
        transformed,
        selected_episode_ids=fixture_ids,
        class_by_instruction=class_by_instruction,
        count_per_class=4,
        panel="fixture",
    )
    scoring_meta = write_panel(
        args.output_dir / "scoring_inputs.npz", scoring_rows, args.tokenizer_dir
    )
    fixture_meta = write_panel(
        args.output_dir / "self_check_inputs.npz", fixture_rows, args.tokenizer_dir
    )
    selection = {
        "artifact_kind": "octo_bridge_debug_action_fidelity_selection",
        "version": 1,
        "slot": "R1",
        "canonical_source_split": "train",
        "train_val_same_episode_identity_set": True,
        "train_val_order_differs": True,
        "source": {
            "octo_release": "v0.1.0",
            "octo_source_commit": OCTO_SOURCE_COMMIT,
            "dlimp_revision": DLIMP_REVISION,
            "checkpoint_revision": CHECKPOINT_REVISION,
            "files": {
                str(path.relative_to(args.octo_source))
                if path.is_relative_to(args.octo_source)
                else path.name: {"sha256": expected, "bytes": path.stat().st_size}
                for path, expected in identities.items()
            },
        },
        "episode_identity_rule": "episode_metadata.file_path + '#' + episode_metadata.episode_id",
        "episode_count": 25,
        "instruction_classes": [
            {"class_index": index, "instruction": instruction}
            for instruction, index in sorted(
                class_by_instruction.items(), key=lambda pair: pair[1]
            )
        ],
        "episode_partition": {
            "rule": "SHA256 domain-separated ordering per instruction; first per class plus second from unique largest class reserved",
            "scoring": sorted(scoring_ids),
            "fixture": sorted(fixture_ids),
        },
        "window_selection": {
            "rule": "SHA256 domain-separated ordering of canonical transformed windows per class",
            "scoring_count": 64,
            "scoring_per_class": 16,
            "fixture_count": 16,
            "fixture_per_class": 4,
            "scoring": scoring_meta,
            "fixture": fixture_meta,
        },
        "protocol": {
            "official_bridge_standardization": True,
            "history_frames": 2,
            "primary_image_shape": [256, 256, 3],
            "wrist": "official padding view",
            "wrist_image_shape": [128, 128, 3],
            "proprio_dimension": 8,
            "tokenizer": "T5-base, checkpoint max_length=16",
            "public_artifacts": "dense tensor-only NPZ; allow_pickle=False required",
        },
    }
    (args.output_dir / "selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n"
    )
    for filename in ("scoring_inputs.npz", "self_check_inputs.npz", "selection.json"):
        path = args.output_dir / filename
        print(
            json.dumps(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
