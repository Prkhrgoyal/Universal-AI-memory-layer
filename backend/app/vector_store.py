"""Local conversation chunking, BYOK embeddings, and persistent Chroma storage."""

import asyncio
from pathlib import Path
from typing import Literal

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.database import db_path


EmbeddingProvider = Literal["openai", "gemini"]
CHROMA_PATH = Path(db_path).parent / "chroma_db"


class LocalVectorStore:
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self.collection = self.client.get_or_create_collection(
            name="conversation_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        # tiktoken lets this local splitter use token-like boundaries rather
        # than a fragile character approximation (512 tokens / 64 overlap).
        self.splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=512,
            chunk_overlap=64,
        )

    async def upsert_session(
        self,
        session_id: str,
        text: str,
        model: str,
        topic: str,
        timestamp: str,
        provider: EmbeddingProvider,
        api_key: str,
    ) -> None:
        chunks = self.splitter.split_text(text)
        if not chunks:
            return
        embeddings = await embed_texts(chunks, provider, api_key, "retrieval_document")
        self.collection.delete(where={"session_id": session_id})
        self.collection.upsert(
            ids=[f"{session_id}:{index}" for index in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {
                    "session_id": session_id,
                    "model": model,
                    "topic": topic,
                    "timestamp": timestamp,
                }
                for _ in chunks
            ],
        )

    async def search(
        self,
        query: str,
        provider: EmbeddingProvider,
        api_key: str,
        limit: int = 4,
    ) -> list[tuple[str, dict[str, str]]]:
        query_embedding = (await embed_texts([query], provider, api_key, "retrieval_query"))[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=limit,
            include=["documents", "metadatas"],
        )
        documents = result.get("documents", [[]])[0] or []
        metadatas = result.get("metadatas", [[]])[0] or []
        return [(document, metadata or {}) for document, metadata in zip(documents, metadatas)]


async def embed_texts(
    texts: list[str],
    provider: EmbeddingProvider,
    api_key: str,
    task_type: str,
) -> list[list[float]]:
    if provider == "openai":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key)
        response = await client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [item.embedding for item in response.data]

    import google.generativeai as genai

    genai.configure(api_key=api_key)

    def embed_one(text: str) -> list[float]:
        response = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type=task_type,
        )
        return response["embedding"]

    return [await asyncio.to_thread(embed_one, text) for text in texts]


vector_store = LocalVectorStore()
