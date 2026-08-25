"""
JARVIS Memory System — v3.2 (Speed-optimized)

Changes:
- Embedding model loaded lazily (not at startup)
- retrieve() skips vector search when all collections are empty
- build_context_string() returns instantly when nothing stored yet
- ChromaDB uses in-memory client option for zero-memory-session speed
"""

import json
import os
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Optional

import chromadb
from config.settings import MEMORY


class MemorySystem:
    def __init__(self):
        self.cfg = MEMORY
        self._short_term: deque = deque(maxlen=self.cfg["max_short_term"])
        self._client: Optional[chromadb.Client] = None
        self._collections: dict = {}
        self._embedding_fn = None
        self._ready = False
        self._total_memories = 0  # cached count — avoids querying DB each call

    async def initialize(self):
        """Initialize ChromaDB. Embedding model loaded lazily on first actual use."""
        os.makedirs(self.cfg["db_path"], exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.cfg["db_path"])

        # Initialize collections WITHOUT embedding function first
        # Embedding model only loaded when we actually need to store/retrieve
        for key, name in self.cfg["collections"].items():
            try:
                self._collections[key] = self._client.get_or_create_collection(
                    name=name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:
                # Collection exists with different config — get it as-is
                self._collections[key] = self._client.get_collection(name=name)

        # Count total stored memories
        self._total_memories = sum(c.count() for c in self._collections.values())
        self._ready = True

    def _ensure_embedding_fn(self):
        """Load embedding model only when actually needed (lazy)."""
        if self._embedding_fn is None:
            from chromadb.utils import embedding_functions
            self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.cfg["embedding_model"]
            )
            # Re-attach embedding function to all collections
            for key, name in self.cfg["collections"].items():
                self._collections[key] = self._client.get_or_create_collection(
                    name=name,
                    embedding_function=self._embedding_fn,
                    metadata={"hnsw:space": "cosine"},
                )

    def add_to_short_term(self, role: str, content: str):
        self._short_term.append({"role": role, "content": content})

    def get_short_term(self) -> list[dict]:
        return list(self._short_term)

    def clear_short_term(self):
        self._short_term.clear()

    async def save(self, memory_type: str, content: str, metadata: dict = None):
        if not self._ready or not content:
            return

        # Load embedding model now (first actual write)
        self._ensure_embedding_fn()

        collection_key = {
            "semantic":   "semantic",
            "preference": "preferences",
        }.get(memory_type, "episodic")

        collection = self._collections[collection_key]
        doc_id = str(uuid.uuid4())
        meta = {
            "timestamp": time.time(),
            "date": datetime.now().isoformat(),
            "type": memory_type,
        }
        if metadata:
            meta.update(metadata)

        collection.add(documents=[content], ids=[doc_id], metadatas=[meta])
        self._total_memories += 1

    async def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        if not self._ready:
            return []

        # SPEED FIX: skip embedding entirely if nothing is stored
        if self._total_memories == 0:
            return []

        # Load embedding model (only reaches here if memories exist)
        self._ensure_embedding_fn()

        top_k = top_k or self.cfg["top_k_retrieval"]
        results = []

        for key, collection in self._collections.items():
            count = collection.count()
            if count == 0:
                continue

            k = min(top_k, count)
            try:
                res = collection.query(
                    query_texts=[query],
                    n_results=k,
                    include=["documents", "metadatas", "distances"],
                )
                for doc, meta, dist in zip(
                    res["documents"][0],
                    res["metadatas"][0],
                    res["distances"][0],
                ):
                    if dist < 0.8:
                        results.append({
                            "content": doc,
                            "type": key,
                            "metadata": meta,
                            "relevance": round(1 - dist, 3),
                        })
            except Exception:
                continue

        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results[:top_k]

    async def build_context_string(self, query: str) -> str:
        # SPEED FIX: instant return when nothing stored
        if self._total_memories == 0:
            return "No memories yet."

        memories = await self.retrieve(query)
        if not memories:
            return "No relevant memories found."

        lines = []
        for m in memories:
            ts = m["metadata"].get("date", "")[:10]
            lines.append(f"[{m['type'].upper()} | {ts} | relevance: {m['relevance']}] {m['content']}")
        return "\n".join(lines)

    async def process_memory_saves(self, memory_saves: list[dict]):
        for item in memory_saves:
            mem_type = item.get("type", "episodic")
            content = item.get("content", "")
            if content:
                await self.save(mem_type, content)

    async def search(self, query: str, collection: str = None) -> list[dict]:
        return await self.retrieve(query, top_k=10)

    def get_stats(self) -> dict:
        if not self._ready:
            return {"status": "not initialized"}
        return {
            "short_term_messages": len(self._short_term),
            "total_memories": self._total_memories,
            "collections": {key: col.count() for key, col in self._collections.items()},
        }
