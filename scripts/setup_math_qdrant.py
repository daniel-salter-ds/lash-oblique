#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "qdrant-client[fastembed]>=1.14",
#   "fastembed>=0.6",
#   "requests>=2.32",
# ]
# ///
import argparse
import os
import pathlib
from typing import Iterable

from qdrant_client import QdrantClient, models

from obliq_common import (
    DEFAULT_ENV_FILE,
    DENSE_MODEL,
    LATE_MODEL,
    SPARSE_MODEL,
    load_env_file,
    openrouter_embeddings,
    point_id,
    read_jsonl,
)

try:
    from fastembed import LateInteractionTextEmbedding
except ImportError as exc:
    raise SystemExit(
        "missing fastembed; run `python3 -m pip install -r requirements.txt`"
    ) from exc

BATCH_SIZE = 16


def batched(items: list[dict], size: int) -> Iterable[list[dict]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


class OpenRouterEmbedder:
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key

    def embed(self, texts: list[str]) -> list[list[float]]:
        return openrouter_embeddings(self.api_key, self.model, texts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".benchmarks/obliq/data")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="obliq_analogues")
    parser.add_argument("--subsets", default="math,writing")
    parser.add_argument("--dense-model", default=DENSE_MODEL)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--enable-late", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    load_env_file(pathlib.Path(args.env_file))
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit(
            f"OPENROUTER_API_KEY is required; set it or provide --env-file {DEFAULT_ENV_FILE}"
        )

    data_root = pathlib.Path(args.data_dir)
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    docs = []
    for subset in subsets:
        subset_dir = data_root / subset
        subset_docs = list(read_jsonl(subset_dir / "corpus.jsonl"))
        docs.extend((subset, doc) for doc in subset_docs)
    if args.limit:
        docs = docs[: args.limit]
    if not docs:
        raise SystemExit(f"no docs found for subsets={subsets} in {data_root}")

    dense_model = OpenRouterEmbedder(args.dense_model, api_key)
    late_model = LateInteractionTextEmbedding(model_name=LATE_MODEL) if args.enable_late else None

    dense_size = len(dense_model.embed(["probe"])[0])
    late_size = len(next(late_model.embed(["probe"]))[0]) if late_model else None

    client = QdrantClient(url=args.qdrant_url)
    if args.recreate or not client.collection_exists(args.collection):
        vectors_config = {
            "dense": models.VectorParams(
                size=dense_size,
                distance=models.Distance.COSINE,
            ),
        }
        if late_size is not None:
            vectors_config["late"] = models.VectorParams(
                size=late_size,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
                hnsw_config=models.HnswConfigDiff(m=0),
            )
        client.recreate_collection(
            collection_name=args.collection,
            vectors_config=vectors_config,
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

    for offset, batch in enumerate(batched(docs, BATCH_SIZE)):
        texts = [doc["text"] for _, doc in batch]
        dense_vectors = dense_model.embed(texts)
        late_vectors = list(late_model.embed(texts)) if late_model else [None] * len(batch)
        points = []
        for (subset, doc), dense, late in zip(batch, dense_vectors, late_vectors):
            doc_id = doc["_id"]
            payload = {
                "subset": subset,
                "doc_id": doc_id,
                "text": doc["text"],
                "metadata": {k: v for k, v in doc.items() if k not in {"_id", "text"}},
            }
            points.append(
                models.PointStruct(
                    id=point_id(subset, doc_id),
                    vector={
                        "dense": [float(v) for v in dense],
                        "bm25": models.Document(text=doc["text"], model=SPARSE_MODEL),
                    },
                    payload=payload,
                )
            )
            if late is not None:
                points[-1].vector["late"] = [[float(v) for v in token] for token in late]
        client.upsert(collection_name=args.collection, points=points)
        print(f"upserted {(offset * BATCH_SIZE) + len(batch)}/{len(docs)}")

    client.create_payload_index(
        collection_name=args.collection,
        field_name="subset",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=args.collection,
        field_name="doc_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    print(f"ready collection={args.collection} subsets={','.join(subsets)} docs={len(docs)}")


if __name__ == "__main__":
    main()
