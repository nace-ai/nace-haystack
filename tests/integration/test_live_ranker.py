# SPDX-FileCopyrightText: 2026-present Nace AI
#
# SPDX-License-Identifier: Apache-2.0

"""Live checks of NaceRanker against prod Drex (console.nace.ai). Synthetic data only."""

import asyncio
import os

import pytest
from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.rankers.nace import NaceRanker
from haystack_integrations.components.rankers.nace import ranker as ranker_module

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.environ.get("NACE_API_KEY"), reason="Set NACE_API_KEY to run the live tests."),
]

QUERY = "How long do I have to return an item for a refund?"
ANSWER = "Items can be returned for a full refund within 30 days of delivery."
DOCUMENTS = [
    Document(content="Our support team answers phone calls from 9 am to 5 pm on weekdays."),
    Document(content=ANSWER),
    Document(content="Standard shipping takes three to five business days."),
    Document(content="Gift cards can't be exchanged for cash."),
]


def test_ranks_the_answer_first():
    ranked = NaceRanker(model="drex-latest").run(query=QUERY, documents=DOCUMENTS)["documents"]
    assert len(ranked) == len(DOCUMENTS)
    assert ranked[0].content == ANSWER
    assert ranked[0].score > 0.5
    assert all(0.0 <= document.score <= 1.0 for document in ranked)
    assert [document.score for document in ranked] == sorted((document.score for document in ranked), reverse=True)


def test_threshold_and_top_k():
    ranked = NaceRanker(model="drex-latest", top_k=3, score_threshold=0.5).run(query=QUERY, documents=DOCUMENTS)
    assert [document.content for document in ranked["documents"]] == [ANSWER]


def test_split_requests_sync_and_async(monkeypatch):
    # Three documents per request exercises splitting without sending 513 documents
    monkeypatch.setattr(ranker_module, "MAX_PASSAGES_PER_REQUEST", 3)
    ranker = NaceRanker(model="drex-latest")
    ranked = ranker.run(query=QUERY, documents=DOCUMENTS)["documents"]
    ranked_async = asyncio.run(ranker.run_async(query=QUERY, documents=DOCUMENTS))["documents"]
    assert ranked[0].content == ranked_async[0].content == ANSWER
    for first, second in zip(ranked, ranked_async, strict=True):
        assert first.score == pytest.approx(second.score, abs=0.05)


def test_bm25_retriever_pipeline():
    store = InMemoryDocumentStore()
    store.write_documents(DOCUMENTS)
    pipeline = Pipeline()
    pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=4))
    pipeline.add_component("ranker", NaceRanker(model="drex-latest", top_k=1))
    pipeline.connect("retriever.documents", "ranker.documents")
    result = pipeline.run({"retriever": {"query": QUERY}, "ranker": {"query": QUERY}})
    assert [document.content for document in result["ranker"]["documents"]] == [ANSWER]
