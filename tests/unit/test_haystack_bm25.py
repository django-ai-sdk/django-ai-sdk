import pytest
from django_ai_sdk.rags.bm25 import BM25QueryExpanderRAG, BM25QueryExpanderRAGConfig
from django_ai_sdk.rags.schemas import RagDocument


class TestHaystackBM25Init:
    def test_init_with_documents(self):
        docs = [RagDocument(id="1", content="test")]
        rag = BM25QueryExpanderRAG(documents=docs)
        assert len(rag.documents) == 1
        assert not rag._is_warmed_up
        assert rag._cached_document_store is None

    def test_init_with_config(self):
        config = BM25QueryExpanderRAGConfig()
        docs = [RagDocument(id="1", content="test")]
        rag = BM25QueryExpanderRAG(documents=docs, config=config)
        assert rag.config == config

    def test_init_stores_documents(self):
        docs = [RagDocument(id="1", content="test")]
        rag = BM25QueryExpanderRAG(documents=docs)
        assert len(rag.documents) == 1


class TestHaystackBM25Warmup:
    @pytest.mark.asyncio
    async def test_warmup_creates_store(self):
        docs = [RagDocument(id=f"doc-{i}", content=f"Content {i}") for i in range(3)]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        assert rag._is_warmed_up
        assert rag._cached_document_store is not None
        assert rag._cached_document_store.count_documents() == 3

    @pytest.mark.asyncio
    async def test_warmup_skip_if_already_warmed(self):
        docs = [RagDocument(id="1", content="test")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()
        assert rag._is_warmed_up

        count_before = rag._cached_document_store.count_documents()

        await rag.warmup()
        assert rag._is_warmed_up
        assert rag._cached_document_store.count_documents() == count_before

    @pytest.mark.asyncio
    async def test_warmup_with_empty_documents(self):
        rag = BM25QueryExpanderRAG(documents=[])
        await rag.warmup()

        assert rag._is_warmed_up
        assert rag._cached_document_store is not None


class TestHaystackBM25AddDocuments:
    @pytest.mark.asyncio
    async def test_add_documents(self):
        docs = [RagDocument(id="1", content="Original")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        new_docs = [RagDocument(id="2", content="New content")]
        await rag.add_documents(new_docs)

        assert rag._cached_document_store.count_documents() == 2

    @pytest.mark.asyncio
    async def test_add_multiple_documents(self):
        docs = [RagDocument(id="1", content="Original")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        new_docs = [
            RagDocument(id="2", content="Second"),
            RagDocument(id="3", content="Third"),
        ]
        await rag.add_documents(new_docs)

        assert rag._cached_document_store.count_documents() == 3

    @pytest.mark.asyncio
    async def test_re_adding_an_edited_document_replaces_it(self):
        rag = BM25QueryExpanderRAG(documents=[RagDocument(id="1", content="Original")])
        await rag.warmup()

        await rag.add_documents([RagDocument(id="1", content="Edited")])

        [doc] = rag._cached_document_store.filter_documents()
        assert doc.content == "Edited"

    @pytest.mark.asyncio
    async def test_add_to_unwarmed_rag(self):
        docs = [RagDocument(id="1", content="Original")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        new_docs = [RagDocument(id="2", content="New")]
        await rag.add_documents(new_docs)

        assert rag._is_warmed_up


class TestHaystackBM25RemoveDocuments:
    @pytest.mark.asyncio
    async def test_remove_documents(self):
        docs = [
            RagDocument(id="1", content="Keep"),
            RagDocument(id="2", content="Remove"),
        ]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        await rag.remove_documents(["2"])

        assert rag._cached_document_store.count_documents() == 1

    @pytest.mark.asyncio
    async def test_remove_nonexistent(self):
        docs = [RagDocument(id="1", content="Only")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        await rag.remove_documents(["nonexistent"])

        assert rag._cached_document_store.count_documents() == 1

    @pytest.mark.asyncio
    async def test_remove_multiple(self):
        docs = [
            RagDocument(id="1", content="First"),
            RagDocument(id="2", content="Second"),
            RagDocument(id="3", content="Third"),
        ]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        await rag.remove_documents(["1", "3"])

        assert rag._cached_document_store.count_documents() == 1


    @pytest.mark.asyncio
    async def test_remaining_documents_are_still_found(self):
        docs = [
            RagDocument(id="1", content="apples grow on trees"),
            RagDocument(id="2", content="bananas are yellow"),
            RagDocument(id="3", content="cherries are red"),
            RagDocument(id="4", content="apples and cherries make a pie"),
        ]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        await rag.remove_documents(["1", "3"])

        store = rag._cached_document_store
        assert sorted(d.id for d in store.filter_documents()) == ["2", "4"]
        assert [d.id for d in store.bm25_retrieval(query="apples", top_k=5)] == ["4"]
        assert [d.id for d in store.bm25_retrieval(query="bananas", top_k=1)] == ["2"]

class TestHaystackBM25RefreshDocuments:
    @pytest.mark.asyncio
    async def test_refresh_documents(self):
        docs = [RagDocument(id="old", content="old")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        new_docs = [RagDocument(id="new", content="new")]
        await rag.refresh_documents(new_docs)

        assert rag._cached_document_store.count_documents() == 1

    @pytest.mark.asyncio
    async def test_refresh_updates_in_place(self):
        docs = [RagDocument(id="old", content="old")]
        rag = BM25QueryExpanderRAG(documents=docs)
        await rag.warmup()

        old_store = rag._cached_document_store

        new_docs = [RagDocument(id="new", content="new")]
        await rag.refresh_documents(new_docs)

        assert rag._cached_document_store is old_store
