"""Fetch pinned, data-only benchmark test splits into a verified JSONL cache."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Union
from urllib.request import urlopen
from uuid import uuid4


_ADAPTER_VERSION = 1
_NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable HF snapshot with ordered SHA-256 hashes of all test shards."""

    source: str
    config: str
    revision: str
    license: str
    count: int
    shard_hashes: tuple[str, ...]


CATALOG = {
    "mmlu": DatasetSpec(
        "cais/mmlu", "all", "c30699e8356da336a370243923dbaf21066bb9fe",
        "mit", 14042,
        ("74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",),
    ),
    "arc-challenge": DatasetSpec(
        "allenai/ai2_arc", "ARC-Challenge", "210d026faf9955653af8916fad021475a3f00453",
        "cc-by-sa-4.0", 1172,
        ("62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",),
    ),
    "gsm8k": DatasetSpec(
        "openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866",
        "mit", 1319,
        ("ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",),
    ),
}


def _rows(spec: DatasetSpec) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Downloading benchmarks requires pyarrow. Install with pip install '.[eval]'."
        ) from exc

    base = f"https://huggingface.co/datasets/{spec.source}/resolve/{spec.revision}"
    total = len(spec.shard_hashes)
    for i, expected in enumerate(spec.shard_hashes):
        url = f"{base}/{spec.config}/test-{i:05d}-of-{total:05d}.parquet"
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
        except OSError as exc:
            raise RuntimeError(f"Cannot download {url}: {exc}") from exc
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Parquet checksum mismatch for {url}")
        with parquet.ParquetFile(io.BytesIO(data)) as shard:
            for batch in shard.iter_batches(batch_size=1024):
                yield from batch.to_pylist()


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected non-empty text")
    return value


def _strings(values: Any) -> list[str]:
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError("expected at least two choices")
    return [_text(value) for value in values]


def _normalize(
    name: str, spec: DatasetSpec, number: int, row: dict[str, Any]
) -> dict[str, Any]:
    metadata = {"dataset": name, "split": "test", "revision": spec.revision}
    if "subject" in row:
        metadata["subject"] = _text(row["subject"])
    record: dict[str, Any] = {
        "id": f"{name}:test:{number}",
        "question": _text(row["question"]),
        "metadata": metadata,
    }
    if name == "gsm8k":
        _, marker, answer = _text(row["answer"]).partition("####")
        answer = answer.strip()
        if not marker or not _NUMBER.fullmatch(answer):
            raise ValueError("expected a single numeric answer after ####")
        record.update(type="free_form", correct_answer=answer.replace(",", ""))
        return record

    if name == "arc-challenge":
        choices = _strings(row["choices"]["text"])
        labels = _strings(row["choices"]["label"])
        if len(labels) != len(choices) or len(set(labels)) != len(labels):
            raise ValueError("expected one unique label per choice")
        index = labels.index(_text(row["answerKey"]))
    else:
        choices = _strings(row["choices"])
        # Some MMLU options have identical text; the source index is authoritative.
        index = row["answer"]
        if type(index) is not int or not 0 <= index < len(choices):
            raise ValueError("invalid zero-based answer index")
    record.update(type="multiple_choice", choices=choices, answer_index=index)
    return record


def _manifest(spec: DatasetSpec, checksum: str) -> dict[str, Any]:
    return {
        "source": spec.source,
        "config": spec.config,
        "split": "test",
        "revision": spec.revision,
        "license": spec.license,
        "adapter_version": _ADAPTER_VERSION,
        "count": spec.count,
        "rejected": 0,
        "sha256": checksum,
    }


def _valid(path: Path, spec: DatasetSpec) -> bool:
    try:
        manifest = json.loads(path.with_name("manifest.json").read_bytes())
        data = path.read_bytes()
    except (OSError, ValueError):
        return False
    return (
        data.count(b"\n") == spec.count
        and manifest == _manifest(spec, hashlib.sha256(data).hexdigest())
    )


def _install(name: str, spec: DatasetSpec, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    token = uuid4().hex
    pending = path.with_name(f".{token}.jsonl")
    manifest = path.with_name(f".{token}.json")
    digest = hashlib.sha256()
    count = 0
    try:
        with pending.open("xb") as stream:
            for count, row in enumerate(_rows(spec), start=1):
                try:
                    record = _normalize(name, spec, count, row)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {name} test row {count}: {exc}") from exc
                line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
        if count != spec.count:
            raise ValueError(f"Expected {spec.count} {name} test rows, got {count}")
        manifest.write_text(
            json.dumps(_manifest(spec, digest.hexdigest()), indent=2), encoding="utf-8"
        )
        # Publish the JSONL last; readers accept the pair only if checksums match.
        manifest.replace(path.with_name("manifest.json"))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)


def ensure_dataset(
    name: str,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    offline: bool = False,
) -> Path:
    """Return verified canonical JSONL, caching under ~/.cache/pithos/eval by default.

    A valid cache needs neither a network connection nor pyarrow. In offline
    mode, missing, stale and damaged entries raise FileNotFoundError.
    """
    if name not in CATALOG:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {', '.join(CATALOG)}")
    spec = CATALOG[name]
    root = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path.home() / ".cache" / "pithos" / "eval"
    )
    path = root / name / spec.revision / f"v{_ADAPTER_VERSION}" / "test.jsonl"
    if not _valid(path, spec):
        if offline:
            raise FileNotFoundError(
                f"Missing or invalid {name} cache at {path}; cannot fetch offline"
            )
        _install(name, spec, path)
    return path
