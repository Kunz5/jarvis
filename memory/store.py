"""
JARVIS Memory System
- Short-term: conversation window (injected context)
- Long-term: ChromaDB vector store (episodic, semantic, preferences)
- Auto-saves important information extracted from conversations
"""

import json
import os
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from config.settings import MEMORY


class MemorySystem:
    def __init__(self):
        self.cfg = MEMORY
        self._short_term: deque = deque(maxlen=self.cfg["max_short_term"])
        self._client: Optional[chromadb.Client] = None
        self._collections: dict = {}
        self._embedding_fn = None
        self._ready = False

    async def initialize(self):
        """Initialize ChromaDB and embedding model."""
        os.makedirs(self.cfg["db_path"], exist_ok=True)

        # Local embedding model — no API calls, no cost
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.cfg["embedding_model"]
        )

        self._client = chromadb.PersistentClient(path=self.cfg["db_path"])

        # Initialize collections
        for key, name in self.cfg["collections"].items():
            self._collections[key] = self._client.get_or_create_collection(
                name=name,
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

        self._ready = True

    def add_to_short_term(self, role: str, content: str):
        """Add message to active conversation window."""
        self._short_term.append({"role": role, "content": content})

    def get_short_term(self) -> list[dict]:
        """Return current conversation window."""
        return list(self._short_term)

    def clear_short_term(self):
        """Reset conversation context (new session)."""
        self._short_term.clear()

    async def save(self, memory_type: str, content: str, metadata: dict = None):
        """Save a memory to long-term storage."""
        if not self._ready:
            return

        collection_key = "episodic"
        if memory_type == "semantic":
            collection_key = "semantic"
        elif memory_type == "preference":
            collection_key = "preferences"

        collection = self._collections[collection_key]
        doc_id = str(uuid.uuid4())

        meta = {
            "timestamp": time.time(),
            "date": datetime.now().isoformat(),
            "type": memory_type,
        }
        if metadata:
            meta.update(metadata)

        collection.add(
            documents=[content],
            ids=[doc_id],
            metadatas=[meta],
        )

    async def retrieve(self, query: str, top_k: int = None) -> list[dict]:
        """Retrieve relevant memories via semantic search."""
        if not self._ready:
            return []

        top_k = top_k or self.cfg["top_k_retrieval"]
        results = []

        for key, collection in self._collections.items():
            count = collection.count()
            if count == 0:
                continue

            k = min(top_k, count)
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
                # Only include memories with reasonable similarity (distance < 0.8)
                if dist < 0.8:
                    results.append({
                        "content": doc,
                        "type": key,
                        "metadata": meta,
                        "relevance": round(1 - dist, 3),
                    })

        # Sort by relevance, return top_k overall
        results.sort(key=lambda x: x["relevance"], reverse=True)
        return results[:top_k]

    async def build_context_string(self, query: str) -> str:
        """Build a memory context string for injection into system prompt."""
        memories = await self.retrieve(query)

        if not memories:
            return "No relevant memories found."

        lines = []
        for m in memories:
            ts = m["metadata"].get("date", "")[:10]
            lines.append(f"[{m['type'].upper()} | {ts} | relevance: {m['relevance']}] {m['content']}")

        return "\n".join(lines)

    async def process_memory_saves(self, memory_saves: list[dict]):
        """Process memory_save array from JARVIS brain response."""
        for item in memory_saves:
            mem_type = item.get("type", "episodic")
            content = item.get("content", "")
            if content:
                await self.save(mem_type, content)

    async def search(self, query: str, collection: str = None) -> list[dict]:
        """Direct search — for explicit memory queries."""
        return await self.retrieve(query, top_k=10)

    def get_stats(self) -> dict:
        """Memory usage statistics."""
        if not self._ready:
            return {"status": "not initialized"}

        stats = {
            "short_term_messages": len(self._short_term),
            "collections": {},
        }
        for key, col in self._collections.items():
            stats["collections"][key] = col.count()

        return stats
