import json
import os
import pathlib
import time
import uuid
from typing import Iterable

import requests

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
DENSE_MODEL = "perplexity/pplx-embed-v1-4b"
SPARSE_MODEL = "Qdrant/bm25"
LATE_MODEL = "colbert-ir/colbertv2.0"
POINT_NAMESPACE = uuid.UUID("47c85e95-6a1c-48dd-bfd9-4b7b4a61f487")
DEFAULT_ENV_FILE = pathlib.Path(__file__).resolve().parents[1] / ".env"


def read_jsonl(path: pathlib.Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def point_id(subset: str, doc_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{subset}/{doc_id}"))


def load_env_file(path: pathlib.Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def openrouter_embeddings(
    api_key: str,
    model: str,
    texts: list[str],
    timeout: int = 120,
) -> list[list[float]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "input": texts}

    response = requests.post(
        OPENROUTER_EMBEDDINGS_URL,
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    if response.status_code == 429:
        time.sleep(5)
        response = requests.post(
            OPENROUTER_EMBEDDINGS_URL,
            headers=headers,
            json=payload,
            timeout=timeout,
        )
    response.raise_for_status()
    data = response.json()["data"]
    data.sort(key=lambda item: item.get("index", 0))
    return [[float(v) for v in item["embedding"]] for item in data]
