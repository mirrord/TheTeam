"""Catalog tests using local records and in-memory Parquet shards only."""

import hashlib
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from pithos.eval.datasets import catalog


MMLU = {
    "question": "Which symbol?",
    "subject": "logic",
    "choices": ["α", "β", "α", "δ"],
    "answer": 2,
}
ARC = {
    "id": "source-12",
    "question": "Which element?",
    "choices": {"text": ["H", "C", "Fe"], "label": ["3", "1", "2"]},
    "answerKey": "1",
}
GSM = {"question": "Value?", "answer": "Calculate 10 + 3.\n#### -1,250.50"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(catalog, "urlopen", fail)


def local_rows(monkeypatch, name, rows):
    entry = replace(catalog.CATALOG[name], count=len(rows))
    monkeypatch.setitem(catalog.CATALOG, name, entry)
    monkeypatch.setattr(catalog, "_rows", lambda spec: iter(rows))
    return entry


@pytest.mark.parametrize(
    "name,row,fields",
    [
        ("mmlu", MMLU, {"choices": MMLU["choices"], "answer_index": 2}),
        ("arc-challenge", ARC, {"choices": ["H", "C", "Fe"], "answer_index": 1}),
        ("gsm8k", GSM, {"correct_answer": "-1250.50"}),
    ],
)
def test_canonical_record_and_stable_id(tmp_path, monkeypatch, name, row, fields):
    spec = local_rows(monkeypatch, name, [row])
    path = catalog.ensure_dataset(name, cache_dir=tmp_path)
    record = json.loads(path.read_bytes())
    metadata = {"dataset": name, "split": "test", "revision": spec.revision}
    if name == "mmlu":
        metadata["subject"] = "logic"
    assert isinstance(record["id"], str) and record["id"]
    assert record == {
        "id": record["id"],
        "type": "free_form" if name == "gsm8k" else "multiple_choice",
        "question": row["question"],
        "metadata": metadata,
        **fields,
    }
    again = catalog.ensure_dataset(name, cache_dir=tmp_path / "fresh")
    assert again.read_bytes() == path.read_bytes()


def test_all_pinned_parquet_shards_and_manifest(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    shards = []
    for question in ("First?", "Second?"):
        output = io.BytesIO()
        pq.write_table(pa.Table.from_pylist([{**MMLU, "question": question}]), output)
        shards.append(output.getvalue())
    hashes = tuple(hashlib.sha256(data).hexdigest() for data in shards)
    spec = replace(catalog.CATALOG["mmlu"], count=2, shard_hashes=hashes)
    monkeypatch.setitem(catalog.CATALOG, "mmlu", spec)
    urls = []

    def fetch(url, timeout):
        urls.append(url)
        return io.BytesIO(shards[len(urls) - 1])

    monkeypatch.setattr(catalog, "urlopen", fetch)
    path = catalog.ensure_dataset("mmlu", cache_dir=tmp_path)
    assert urls == [
        f"https://huggingface.co/datasets/cais/mmlu/resolve/{spec.revision}/"
        f"all/test-{i:05d}-of-00002.parquet"
        for i in range(2)
    ]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert [row["question"] for row in rows] == ["First?", "Second?"]
    assert rows[0]["id"] != rows[1]["id"]
    manifest = json.loads(path.with_name("manifest.json").read_bytes())
    assert manifest["source"] == "cais/mmlu"
    assert manifest["revision"] == spec.revision
    assert manifest["license"].lower() == "mit"
    assert manifest["adapter_version"]
    assert manifest["count"] == 2 and manifest["rejected"] == 0
    assert manifest["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_offline_miss_and_unknown_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="offline"):
        catalog.ensure_dataset("mmlu", cache_dir=tmp_path, offline=True)
    with pytest.raises(ValueError, match="Unknown"):
        catalog.ensure_dataset("../invalid", cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("damage", ["content", "revision", "count", "unreadable"])
def test_local_reuse_integrity_and_repair(tmp_path, monkeypatch, damage):
    local_rows(monkeypatch, "mmlu", [MMLU])
    path = catalog.ensure_dataset("mmlu", cache_dir=tmp_path)
    original = path.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(catalog, "_rows", lambda spec: pytest.fail("cache miss"))
        for offline in (True, False):
            assert catalog.ensure_dataset(
                "mmlu", cache_dir=tmp_path, offline=offline
            ) == path
    manifest = path.with_name("manifest.json")
    if damage == "content":
        path.write_bytes(original.replace(b"symbol", b"animal"))
    elif damage == "unreadable":
        manifest.write_bytes(b"{")
    else:
        data = json.loads(manifest.read_bytes())
        data[damage] = 123
        manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="offline"):
        catalog.ensure_dataset("mmlu", cache_dir=tmp_path, offline=True)
    assert catalog.ensure_dataset("mmlu", cache_dir=tmp_path).read_bytes() == original
    assert catalog.ensure_dataset("mmlu", cache_dir=tmp_path, offline=True) == path


@pytest.mark.parametrize(
    "name,valid,invalid",
    [
        ("mmlu", MMLU, {"answer": -1}),
        ("mmlu", MMLU, {"answer": True}),
        ("mmlu", MMLU, {"question": " "}),
        ("arc-challenge", ARC, {"answerKey": "missing"}),
        ("arc-challenge", ARC, {"choices": {"label": ["1", "1"], "text": ["a", "b"]}}),
        ("arc-challenge", ARC, {"choices": {"label": ["1"], "text": ["a", "b"]}}),
        ("gsm8k", GSM, {"answer": "10 + 3 = 13"}),
        ("gsm8k", GSM, {"answer": "#### 13 or 14"}),
        ("gsm8k", GSM, {"answer": "#### 1,2"}),
    ],
)
def test_invalid_row_aborts_install(tmp_path, monkeypatch, name, valid, invalid):
    local_rows(monkeypatch, name, [valid, {**valid, **invalid}])
    with pytest.raises(ValueError, match=f"{name}.*row 2"):
        catalog.ensure_dataset(name, cache_dir=tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_incomplete_split_is_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_rows", lambda spec: iter([MMLU]))
    with pytest.raises(ValueError, match="14042"):
        catalog.ensure_dataset("mmlu", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_failed_manifest_publication_leaves_no_dataset(tmp_path, monkeypatch):
    local_rows(monkeypatch, "mmlu", [MMLU])
    replace_file = Path.replace

    def fail_manifest(source, target):
        if target.name == "manifest.json":
            raise OSError("manifest unavailable")
        return replace_file(source, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    with pytest.raises(OSError, match="manifest unavailable"):
        catalog.ensure_dataset("mmlu", cache_dir=tmp_path)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_reject_bad_download_before_reading_parquet(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.parquet")
    monkeypatch.setattr(catalog, "urlopen", lambda url, timeout: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="checksum"):
        catalog.ensure_dataset("gsm8k", cache_dir=tmp_path)
    assert not list(tmp_path.rglob("*.jsonl"))


def test_missing_optional_dependency_explains_install(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(RuntimeError, match=r"\[eval\]"):
        catalog.ensure_dataset("gsm8k", cache_dir=tmp_path)
