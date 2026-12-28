from __future__ import annotations

import json

from core.config import Settings, configure_ml_environment, get_settings
from ml.embeddings import SentenceTransformerTextEmbedder
from ml.retrieval import load_faiss_vector_index
from services.search import SearchService


def create_search_service_from_artifacts(settings: Settings | None = None) -> SearchService:
    resolved_settings = settings or get_settings()
    configure_ml_environment(resolved_settings)
    model_name = resolved_settings.embedding_model
    mapping = resolved_settings.embedding_joke_ids_path
    if mapping.is_file():
        metadata = json.loads(mapping.read_text(encoding="utf-8"))
        if isinstance(metadata, dict) and metadata.get("embedding_model", model_name) != model_name:
            raise ValueError("Encoder does not match the FAISS artifact metadata")
    if resolved_settings.hf_home and model_name in {"BAAI/bge-m3", "deepvk/USER-bge-m3"}:
        local_model = resolved_settings.hf_home.parent / "models" / model_name
        if (local_model / "modules.json").is_file() and any(
            (local_model / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
        ):
            model_name = str(local_model)
    embedder = SentenceTransformerTextEmbedder(
        model_name,
        token=resolved_settings.hf_token,
    )
    index = load_faiss_vector_index(
        index_path=resolved_settings.faiss_index_path,
        joke_ids_path=resolved_settings.embedding_joke_ids_path,
    )
    return SearchService(embedder=embedder, index=index)
