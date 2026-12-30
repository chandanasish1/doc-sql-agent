"""Semantic chunker (512 tokens, 64 overlap) -> Qdrant dense vectors + BM25 sparse index."""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingestion.pdf_processor import ProcessedPage

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-/.][a-zA-Z0-9]+)*")


@dataclass
class TextChunk:
    """Metadata-enriched narrative chunk indexed into both Qdrant and BM25."""

    chunk_id: str
    text: str
    doc_name: str
    company: str
    fiscal_year: int
    quarter: str
    page_num: int
    chunk_index: int
    is_table_page: bool = False


def tokenize_financial_text(text: str) -> list[str]:
    """Lowercase tokenizer preserving financial tokens like 'fy25', '10-q', 'q4', 'r&d', '46.2'."""
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text or "")]


def _estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.3 tokens per whitespace word)."""
    return max(1, int(len(text.split()) * 1.3))


def chunk_page_text(
    page: ProcessedPage,
    chunk_size_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[TextChunk]:
    """Split a PDF page into ~512-token chunks with ~64-token overlap, preserving provenance."""
    raw = re.sub(r"[ \t]+", " ", page.text or "").strip()
    if len(raw) < 40:
        return []

    # Split into paragraphs first to keep narrative cohesion intact
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if _estimate_tokens(para) <= chunk_size_tokens:
            units.append(para)
        else:
            # Split long paragraphs on sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                if _estimate_tokens(s) <= chunk_size_tokens:
                    units.append(s)
                else:
                    # Hard word wrap fallback for giant unbroken tables
                    words = s.split()
                    step = max(32, int(chunk_size_tokens / 1.3))
                    for i in range(0, len(words), step):
                        units.append(" ".join(words[i : i + step]))

    chunks: list[TextChunk] = []
    current_parts: list[str] = []
    current_tokens = 0
    chunk_idx = 0

    def _emit(parts: list[str], idx: int) -> TextChunk:
        text_body = "\n\n".join(parts).strip()
        # Prefix lightweight contextual header so dense/sparse retrieval matches company & period
        header = f"[{page.company} FY{page.fiscal_year} {page.quarter} | {page.source_doc} p.{page.page_num}]"
        full_text = f"{header}\n{text_body}"
        cid_raw = f"{page.source_doc}|p{page.page_num}|c{idx}|{hashlib.md5(text_body.encode()).hexdigest()[:10]}"
        chunk_id = hashlib.sha256(cid_raw.encode()).hexdigest()[:32]
        return TextChunk(
            chunk_id=chunk_id,
            text=full_text,
            doc_name=page.source_doc,
            company=page.company,
            fiscal_year=page.fiscal_year,
            quarter=page.quarter,
            page_num=page.page_num,
            chunk_index=idx,
            is_table_page=page.has_table,
        )

    for unit in units:
        utoks = _estimate_tokens(unit)
        if current_parts and current_tokens + utoks > chunk_size_tokens:
            chunks.append(_emit(current_parts, chunk_idx))
            chunk_idx += 1

            # Retain trailing overlap (~overlap_tokens)
            overlap_parts: list[str] = []
            otoks = 0
            for prev in reversed(current_parts):
                ptoks = _estimate_tokens(prev)
                if overlap_parts and otoks + ptoks > overlap_tokens:
                    break
                overlap_parts.append(prev)
                otoks += ptoks
            current_parts = list(reversed(overlap_parts))
            current_tokens = otoks

        current_parts.append(unit)
        current_tokens += utoks

    if current_parts:
        chunks.append(_emit(current_parts, chunk_idx))

    return chunks


def _chunk_id_to_uint64(chunk_id: str) -> int:
    """Deterministic positive 63-bit integer ID for Qdrant points."""
    return int(chunk_id[:15], 16)


def index_chunks(
    pages: Iterable[ProcessedPage],
    settings: Settings | None = None,
    recreate_collection: bool = True,
) -> dict[str, int]:
    """Chunk pages, upsert dense embeddings to Qdrant, and save BM25 pickle index."""
    cfg = settings or get_settings()
    all_chunks: list[TextChunk] = []
    for p in pages:
        all_chunks.extend(
            chunk_page_text(
                p,
                chunk_size_tokens=cfg.chunk_size_tokens,
                overlap_tokens=cfg.chunk_overlap_tokens,
            )
        )

    if not all_chunks:
        logger.warning("No text chunks produced; skipping Qdrant & BM25 indexing.")
        return {"chunks": 0}

    logger.info("Building dense embeddings for %d chunks using %s...", len(all_chunks), cfg.embedding_model)
    embedder = SentenceTransformer(cfg.embedding_model, device="cpu")
    texts = [c.text for c in all_chunks]
    vectors = embedder.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    dim = int(vectors.shape[1])

    client = QdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key or None,
        timeout=30.0,
    )

    if recreate_collection and client.collection_exists(cfg.qdrant_collection):
        client.delete_collection(cfg.qdrant_collection)

    if not client.collection_exists(cfg.qdrant_collection):
        client.create_collection(
            collection_name=cfg.qdrant_collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        # Create payload keyword/integer indexes for fast metadata filtering
        for field_name, schema_type in (
            ("company", PayloadSchemaType.KEYWORD),
            ("quarter", PayloadSchemaType.KEYWORD),
            ("doc_name", PayloadSchemaType.KEYWORD),
            ("fiscal_year", PayloadSchemaType.INTEGER),
            ("page_num", PayloadSchemaType.INTEGER),
        ):
            client.create_payload_index(
                collection_name=cfg.qdrant_collection,
                field_name=field_name,
                field_schema=schema_type,
            )

    # Batch upsert into Qdrant
    batch_size = 128
    for start in range(0, len(all_chunks), batch_size):
        end = start + batch_size
        points = [
            PointStruct(
                id=_chunk_id_to_uint64(chunk.chunk_id),
                vector=vectors[i].tolist(),
                payload=asdict(chunk),
            )
            for i, chunk in enumerate(all_chunks[start:end], start=start)
        ]
        client.upsert(collection_name=cfg.qdrant_collection, points=points, wait=True)

    # Persist BM25 sparse index + chunk payloads together
    tokenized_corpus = [tokenize_financial_text(c.text) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    cfg.bm25_index_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.bm25_index_path.open("wb") as f:
        pickle.dump(
            {
                "bm25": bm25,
                "chunks": [asdict(c) for c in all_chunks],
            },
            f,
        )

    logger.info(
        "Indexed %d chunks into Qdrant collection '%s' (dim=%d) and saved BM25 index to %s.",
        len(all_chunks),
        cfg.qdrant_collection,
        dim,
        cfg.bm25_index_path,
    )
    return {"chunks": len(all_chunks), "dim": dim}
