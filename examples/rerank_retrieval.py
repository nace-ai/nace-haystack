# SPDX-FileCopyrightText: 2026-present Nace AI
#
# SPDX-License-Identifier: Apache-2.0

"""Retrieve with BM25, then rerank the candidates with Drex probabilities.

From the repository root, with NACE_API_KEY set:
    python examples/rerank_retrieval.py

Each query makes one billed Drex request for all the retrieved documents.
"""

from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.rankers.nace import NaceRanker

# A synthetic help-centre knowledge base
ARTICLES = [
    ("Returns", "Items can be returned for a full refund within 30 days of delivery."),
    ("Returns", "Return shipping is free when the item arrived damaged or was the wrong item."),
    ("Refunds", "A refund reaches your card 5 to 10 business days after we receive the returned item."),
    ("Shipping", "Standard shipping takes three to five business days."),
    ("Shipping", "Orders placed before noon ship the same day."),
    ("Gift cards", "Gift cards can't be exchanged for cash or returned for a refund."),
    ("Support", "Our support team answers phone calls from 9 am to 5 pm on weekdays."),
    ("Account", "You can change your delivery address until the order ships."),
]


def build_pipeline() -> Pipeline:
    """BM25 retrieves broadly; NaceRanker keeps the passages that help answer the question."""
    store = InMemoryDocumentStore()
    store.write_documents([Document(content=text, meta={"topic": topic}) for topic, text in ARTICLES])
    pipeline = Pipeline()
    pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=6))
    pipeline.add_component(
        "ranker",
        NaceRanker(
            model="drex-latest",
            top_k=3,
            # Drop passages Drex thinks don't help, so a weak query can return fewer than top_k
            score_threshold=0.5,
            # The ranker reads "Returns\nItems can be returned ..." for each passage
            meta_fields_to_embed=["topic"],
        ),
    )
    pipeline.connect("retriever.documents", "ranker.documents")
    return pipeline


def rerank(pipeline: Pipeline, query: str) -> list[Document]:
    """Return the reranked documents for one query."""
    result = pipeline.run({"retriever": {"query": query}, "ranker": {"query": query}})
    return result["ranker"]["documents"]


def main() -> None:
    pipeline = build_pipeline()
    for query in ["How long do I have to return something for a refund?", "When will my refund arrive?"]:
        print(query)
        for document in rerank(pipeline, query):
            print(f"  {document.score:.2f}  [{document.meta['topic']}] {document.content}")


if __name__ == "__main__":
    main()
