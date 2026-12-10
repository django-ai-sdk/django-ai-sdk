from __future__ import annotations

from uuid import uuid4

import pytest
from django_ai_sdk.rags.components import MultiQueryBM25Retriever
from haystack import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore

SHIPPING = "Orders to Germany arrive in 2 to 3 days."


def test_the_bm25_retriever_builds_and_retrieves():
    store = InMemoryDocumentStore()
    store.write_documents([Document(content=SHIPPING)])

    retriever = MultiQueryBM25Retriever(store, top_k=3)

    assert [d.content for d in retriever.retrieve("Germany", top_k=3)["documents"]] == [SHIPPING]


def test_the_chroma_retriever_builds_and_retrieves():
    pytest.importorskip("chromadb")
    from django_ai_sdk.rags.chroma import MultiQueryChromaRetriever
    from haystack_integrations.document_stores.chroma import ChromaDocumentStore

    store = ChromaDocumentStore(collection_name=f"multi-query-{uuid4().hex}")
    store.write_documents([Document(content=SHIPPING)])

    retriever = MultiQueryChromaRetriever(store, top_k=3)

    assert [d.content for d in retriever.retrieve("Germany", top_k=3)["documents"]] == [SHIPPING]
