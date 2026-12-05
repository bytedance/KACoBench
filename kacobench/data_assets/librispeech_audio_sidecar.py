# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Prepare LibriSpeech FLAC files and their sample manifest.

Audio bytes are stored as ``<recipe>.audio/<raw-sha256>.flac`` and referenced by
``<recipe>.audio.json``. Raw hashes retain stable filenames; decoded metadata
retains the existing resource format. Native mono/16 kHz audio is decoded with
soundfile without resampling or downmixing. Existing content-addressed blobs
are reused as-is.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .manifest import write_atomic


SIDECAR_FORMAT = "kaco-librispeech-audio-sidecar"
SIDECAR_VERSION = 1
LIBRISPEECH_SAMPLE_RATE = 16_000
LIBRISPEECH_CHANNELS = 1
SIDECAR_ORDINAL_FIELD = "audio_sidecar_ordinal"
SIDECAR_SHA256_FIELD = "audio_sha256"
SIDECAR_NUM_SAMPLES_FIELD = "audio_num_samples"
SIDECAR_RECORD_KEY_FIELD = "audio_record_key"

__all__ = [
    "SIDECAR_FORMAT",
    "SIDECAR_VERSION",
    "LIBRISPEECH_SAMPLE_RATE",
    "LIBRISPEECH_CHANNELS",
    "SIDECAR_ORDINAL_FIELD",
    "SIDECAR_SHA256_FIELD",
    "SIDECAR_NUM_SAMPLES_FIELD",
    "SIDECAR_RECORD_KEY_FIELD",
    "AudioSidecarError",
    "AudioSidecarCorrupt",
    "AudioSidecarLayout",
    "DecodedAudio",
    "AudioBlobRecord",
    "AudioSidecarManifest",
    "sidecar_layout",
    "datasets5_audio_bytes",
    "decode_flac_mono_f32",
    "materialize_librispeech_audio_sidecar",
    "audio_sidecar_record_reference",
]


class AudioSidecarError(RuntimeError):
    """Base class for sidecar preparation failures."""


class AudioSidecarCorrupt(AudioSidecarError):
    """Decoded geometry or record identity failed validation."""


@dataclass(frozen=True)
class AudioSidecarLayout:
    recipe_cache_path: Path
    cache_root: Path
    recipe_stem: str
    manifest_path: Path
    blob_dir: Path
    manifest_relative: str
    blob_dir_relative: str


@dataclass(frozen=True)
class DecodedAudio:
    samples: (
        Any  # numpy.ndarray[float32, shape=(num_samples,)], kept lazy at module import
    )
    sample_rate: int
    channels: int
    num_samples: int
    pcm_f32le_sha256: str


@dataclass(frozen=True)
class AudioBlobRecord:
    ordinal: int
    record_key: str
    blob: str
    sha256: str
    num_bytes: int
    sample_rate: int
    channels: int
    num_samples: int
    pcm_f32le_sha256: str

    def to_mapping(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "record_key": self.record_key,
            "blob": self.blob,
            "sha256": self.sha256,
            "num_bytes": self.num_bytes,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "num_samples": self.num_samples,
            "pcm_f32le_sha256": self.pcm_f32le_sha256,
        }


@dataclass(frozen=True)
class AudioSidecarManifest:
    recipe_stem: str
    records: tuple[AudioBlobRecord, ...]
    format: str = SIDECAR_FORMAT
    version: int = SIDECAR_VERSION

    def to_mapping(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "version": self.version,
            "recipe_stem": self.recipe_stem,
            "records": [record.to_mapping() for record in self.records],
        }

    def record_references(self) -> tuple[dict[str, Any], ...]:
        """Small JSON-safe references to merge into the corresponding processed dataset rows."""
        return tuple(audio_sidecar_record_reference(record) for record in self.records)


def sidecar_layout(recipe_cache_path: str | Path) -> AudioSidecarLayout:
    """Derive sidecar locations from the ordinary ``<recipe>.json`` dataset cache path."""
    recipe = Path(recipe_cache_path).absolute()
    stem = recipe.stem
    cache_root = recipe.parent
    manifest_name = f"{stem}.audio.json"
    blob_dir_name = f"{stem}.audio"
    return AudioSidecarLayout(
        recipe_cache_path=recipe,
        cache_root=cache_root,
        recipe_stem=stem,
        manifest_path=cache_root / manifest_name,
        blob_dir=cache_root / blob_dir_name,
        manifest_relative=manifest_name,
        blob_dir_relative=blob_dir_name,
    )


def _write_file(path: Path, data: bytes) -> None:
    write_atomic(path, data)
    path.chmod(0o644)


def datasets5_audio_bytes(audio_payload: Any) -> bytes:
    """Extract raw bytes from a datasets-5 ``Audio(decode=False)`` payload."""
    if isinstance(audio_payload, Mapping):
        audio_payload = audio_payload["bytes"]
    return bytes(audio_payload)


def decode_flac_mono_f32(raw_flac: bytes) -> DecodedAudio:
    """Decode and validate native mono/16 kHz FLAC through the lazy ``soundfile`` backend."""
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(raw_flac), mode="r") as handle:
        fmt = str(handle.format).upper()
        sample_rate = int(handle.samplerate)
        channels = int(handle.channels)
        declared_frames = int(handle.frames)
        # The evaluator consumes these samples as native mono 16 kHz audio.
        if (fmt, sample_rate, channels) != (
            "FLAC",
            LIBRISPEECH_SAMPLE_RATE,
            LIBRISPEECH_CHANNELS,
        ):
            raise AudioSidecarCorrupt(
                f"LibriSpeech audio is {fmt} {sample_rate} Hz x{channels}, "
                "expected native mono 16 kHz FLAC"
            )
        samples_2d = handle.read(dtype="float32", always_2d=True)

    values = np.asarray(samples_2d, dtype=np.float32)
    # A short read would silently change num_samples and the PCM digest.
    if values.shape[0] != declared_frames:
        raise AudioSidecarCorrupt(
            f"decoded frame count {values.shape[0]} != FLAC metadata {declared_frames}"
        )
    mono = np.ascontiguousarray(values[:, 0], dtype=np.float32)
    pcm_bytes = np.asarray(mono, dtype="<f4").tobytes(order="C")
    return DecodedAudio(
        samples=mono,
        sample_rate=sample_rate,
        channels=channels,
        num_samples=int(mono.shape[0]),
        pcm_f32le_sha256=hashlib.sha256(pcm_bytes).hexdigest(),
    )


def _record_key(row: Mapping[str, Any], ordinal: int, field: str | None) -> str:
    value = row.get(field) if field else None
    return str(ordinal) if value is None else str(value)


def _manifest_bytes(manifest: AudioSidecarManifest) -> bytes:
    return (
        json.dumps(
            manifest.to_mapping(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        + "\n"
    ).encode("utf-8")


def materialize_librispeech_audio_sidecar(
    rows: Sequence[Mapping[str, Any]],
    recipe_cache_path: str | Path,
    *,
    audio_field: str = "audio",
    record_key_field: str | None = "id",
) -> AudioSidecarManifest:
    """Materialize one recipe's content-addressed FLAC sidecar and its manifest."""
    layout = sidecar_layout(recipe_cache_path)
    layout.blob_dir.mkdir(parents=True, exist_ok=True)

    records: list[AudioBlobRecord] = []
    keys: set[str] = set()
    for ordinal, row in enumerate(rows):
        key = _record_key(row, ordinal, record_key_field)
        if key in keys:
            raise AudioSidecarCorrupt(f"duplicate audio record_key {key!r}")
        keys.add(key)
        raw = datasets5_audio_bytes(row[audio_field])
        decoded = decode_flac_mono_f32(raw)
        digest = hashlib.sha256(raw).hexdigest()
        relative_blob = f"{layout.blob_dir_relative}/{digest}.flac"

        # Blobs are content-addressed and published atomically, so an existing file is final.
        blob_path = layout.blob_dir / f"{digest}.flac"
        if not blob_path.exists():
            _write_file(blob_path, raw)

        records.append(
            AudioBlobRecord(
                ordinal=ordinal,
                record_key=key,
                blob=relative_blob,
                sha256=digest,
                num_bytes=len(raw),
                sample_rate=decoded.sample_rate,
                channels=decoded.channels,
                num_samples=decoded.num_samples,
                pcm_f32le_sha256=decoded.pcm_f32le_sha256,
            )
        )

    manifest = AudioSidecarManifest(layout.recipe_stem, tuple(records))
    _write_file(layout.manifest_path, _manifest_bytes(manifest))
    return manifest


def audio_sidecar_record_reference(record: AudioBlobRecord) -> dict[str, Any]:
    """The non-audio fields a main JSON dataset row needs to resolve its sidecar record.

    Ordinal, record key, content identity and sample count let the evaluator join
    audio and transcript rows without pairing a transcript with the wrong utterance.
    """
    return {
        SIDECAR_ORDINAL_FIELD: record.ordinal,
        SIDECAR_SHA256_FIELD: record.sha256,
        SIDECAR_NUM_SAMPLES_FIELD: record.num_samples,
        SIDECAR_RECORD_KEY_FIELD: record.record_key,
    }
