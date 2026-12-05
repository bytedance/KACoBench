#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the fixed BGE candidate pool with the original Anserini BM25 recipe."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.assets.asset_utils import download
from kacobench.data_assets.recipes import RECIPE_DIR

KEY = "beir_trec_covid_anserini_bm25_top100"
RECIPE = RECIPE_DIR / f"{KEY}.json"


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def opaque(role, value):
    return (
        f"tc_{role}_"
        + hashlib.sha256(f"trec-covid-bm25-v1:{role}:{value}".encode()).hexdigest()[:32]
    )


def build(source_root, output_root, bm25_python):
    import pyarrow.parquet as pq

    recipe = json.loads(RECIPE.read_text())
    for spec in recipe["source"]["files"]:
        download(
            spec["url"],
            source_root / spec["path"],
        )
    corpus = {
        str(row["_id"]): row
        for row in pq.read_table(source_root / "corpus.parquet").to_pylist()
    }
    queries = {
        str(row["_id"]): row["text"]
        for row in pq.read_table(source_root / "queries.parquet").to_pylist()
    }
    with (source_root / "qrels.test.tsv").open() as stream:
        qrels = {
            (row["query-id"], row["corpus-id"]): max(0, int(row["score"]))
            for row in csv.DictReader(stream, delimiter="\t")
        }
    query_ids = sorted(queries, key=int)
    if len(query_ids) != 50 or len(corpus) != 171332:
        raise ValueError("TREC-COVID source universe differs")
    collection = source_root / "collection"
    indexed = [
        dict(id=key, contents=row["text"], title=row["title"])
        for key, row in corpus.items()
        if row["text"].strip()
    ]
    if len(indexed) != 129192:
        raise ValueError("TREC-COVID nonempty corpus count differs")
    write_rows(collection / "corpus.jsonl", indexed)
    write_rows(
        source_root / "queries.jsonl",
        [dict(id=key, text=queries[key]) for key in query_ids],
    )
    pool_path = source_root / "candidate_pool.json"
    # This separate interpreter contains only the pinned Pyserini preparation
    # dependencies. It cannot replace Torch or Transformers in the benchmark env.
    subprocess.run(
        [
            str(bm25_python),
            str(Path(__file__).resolve()),
            "--bm25-worker",
            "--source-root",
            str(source_root),
        ],
        check=True,
    )
    pools = json.loads(pool_path.read_text())
    inputs, references = [], []
    for query in query_ids:
        hits = pools[query]
        if len(hits) != 100 or len(set(hits)) != 100:
            raise ValueError(
                f"BM25 did not return 100 distinct documents for query {query}"
            )
        for rank, doc in enumerate(hits, 1):
            document = corpus[doc]
            pair = len(inputs)
            inputs.append(
                dict(
                    pair_id=pair,
                    query_text=queries[query],
                    document_text=(document["title"] + " " + document["text"]).strip(),
                )
            )
            references.append(
                dict(
                    pair_id=pair,
                    query_id=opaque("query", query),
                    document_id=opaque("document", doc),
                    candidate_rank=rank,
                    relevance_grade=qrels.get((query, doc), 0),
                )
            )
    for role, rows in [("input", inputs), ("reference", references)]:
        binding = recipe["processed"][role]
        path = output_root / "processed" / binding["relative_path"]
        write_rows(path, rows)
    shutil.copyfile(RECIPE, output_root / f"{KEY}.manifest.json")


def bm25_worker(root):
    import importlib.metadata

    try:
        subprocess.run(["java", "-version"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "BGE BM25 preparation needs Java 11+; install it and rerun"
        ) from exc
    if importlib.metadata.version("pyserini") != "0.12.0":
        raise ValueError("BGE preparation requires pyserini==0.12.0")
    index = root / "index"
    # Rebuild the index rather than appending duplicate documents on retries.
    if index.exists():
        shutil.rmtree(index)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pyserini.index",
            "-collection",
            "JsonCollection",
            "-generator",
            "DefaultLuceneDocumentGenerator",
            "-threads",
            "1",
            "-input",
            str(root / "collection"),
            "-index",
            str(index),
            "-storeRaw",
            "-storePositions",
            "-storeDocvectors",
        ],
        check=True,
    )
    from pyserini.search import SimpleSearcher

    searcher = SimpleSearcher(str(index))
    searcher.set_bm25(0.9, 0.4)
    pools = {}
    for line in (root / "queries.jsonl").read_text().splitlines():
        query = json.loads(line)
        pools[query["id"]] = [
            hit.docid
            for hit in searcher.search(
                query["text"], k=100, fields={"contents": 1.0, "title": 1.0}
            )
        ]
    (root / "candidate_pool.json").write_text(json.dumps(pools, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--bm25-python", type=Path)
    parser.add_argument("--bm25-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.bm25_worker:
        bm25_worker(args.source_root)
    else:
        if not args.output_root or not args.bm25_python:
            parser.error("--output-root and --bm25-python are required")
        build(args.source_root, args.output_root, args.bm25_python)
        print(f"READY BGE: {args.output_root}")


if __name__ == "__main__":
    main()
