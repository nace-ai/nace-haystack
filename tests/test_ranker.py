# SPDX-FileCopyrightText: 2026-present Nace AI
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
import runpy
from pathlib import Path

import httpx
import nace_sdk
import pytest
from haystack import Document, Pipeline
from haystack.core.serialization import component_from_dict
from haystack.utils import Secret

from haystack_integrations.common.nace.client import (
    CLIENT_NAME,
    RANKER_CLIENT_NAME,
    make_async_client,
    make_client,
)
from haystack_integrations.components.rankers.nace import (
    DEFAULT_INSTRUCTIONS,
    MAX_CONCURRENT_REQUESTS,
    MAX_PASSAGE_BYTES_PER_REQUEST,
    MAX_PASSAGES_PER_REQUEST,
    NaceRanker,
)
from haystack_integrations.components.rankers.nace import ranker as ranker_module
from haystack_integrations.components.rankers.nace.ranker import chunk_ranges

COMPONENT_TYPE = "haystack_integrations.components.rankers.nace.ranker.NaceRanker"
QUERY = "Who won the 2026 city race?"


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("NACE_API_KEY", "nace_sk_test")
    monkeypatch.delenv("NACE_BASE_URL", raising=False)


def _probability(instructions: str) -> float:
    # Each test passage carries its probability as text, such as "[0.7]", so answers follow the passage wherever it
    # lands in a request
    match = re.search(r"\[(\d\.\d+)\]", instructions)
    return float(match.group(1)) if match else 0.5


class FakeDrex:
    """An httpx transport that answers like Drex and records every request."""

    def __init__(self, answer=None) -> None:
        self.requests: list[httpx.Request] = []
        self.answer = answer or (lambda question: {"type": "noul", "noul": _probability(question["instructions"])})

    def bodies(self) -> list[dict]:
        return [json.loads(request.content) for request in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        # An answer of `None` leaves the question unanswered
        answers = {
            question_id: answer
            for question_id, question in body["questions"].items()
            if (answer := self.answer(question)) is not None
        }
        return httpx.Response(200, json={"model": "drex-max-v2", "answers": answers, "usage": {"input_tokens": 1}})


@pytest.fixture
def drex(api_key, monkeypatch):  # noqa: ARG001  # the client needs NACE_API_KEY
    fake = FakeDrex()
    transport = httpx.MockTransport(fake)

    def sync_client(options):
        return make_client(options | {"transport": transport})

    def async_client(options):
        return make_async_client(options | {"transport": transport})

    monkeypatch.setattr(ranker_module, "make_client", sync_client)
    monkeypatch.setattr(ranker_module, "make_async_client", async_client)
    return fake


def _documents(*probabilities: float) -> list[Document]:
    return [Document(content=f"Passage {index} [{p}]", score=0.1) for index, p in enumerate(probabilities)]


@pytest.mark.usefixtures("api_key")
class TestInit:
    def test_defaults(self):
        ranker = NaceRanker()
        assert ranker.top_k is None
        assert ranker.score_threshold is None
        assert ranker.instructions == DEFAULT_INSTRUCTIONS == "Does this passage help answer the question?"
        assert ranker.meta_fields_to_embed == []
        assert ranker.meta_data_separator == "\n"
        assert ranker.api_key == Secret.from_env_var("NACE_API_KEY")
        assert ranker.api_base_url == "https://console.nace.ai"
        assert ranker._client is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"top_k": 0}, "top_k must be an integer > 0"),
            ({"top_k": -1}, "top_k must be an integer > 0"),
            ({"top_k": 1.5}, "top_k must be an integer > 0"),
            ({"top_k": 2.0}, "top_k must be an integer > 0"),
            ({"top_k": True}, "top_k must be an integer > 0"),
            ({"score_threshold": 1.5}, "between 0 and 1"),
            ({"score_threshold": -0.1}, "between 0 and 1"),
            ({"instructions": "  "}, "instructions must not be empty"),
        ],
    )
    def test_invalid(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            NaceRanker(**kwargs)

    def test_custom_host_needs_explicit_key(self):
        with pytest.raises(ValueError, match="explicit provider api_key"):
            NaceRanker(api_base_url="https://drex.example.com")


class TestRequest:
    def test_one_request_with_one_noul_question_per_document(self, drex):
        documents = [Document(content="Ada won the race."), Document(content="The library opens at 9.")]
        NaceRanker(model="drex-latest").run(query=QUERY, documents=documents)
        assert len(drex.requests) == 1
        request = drex.requests[0]
        assert request.url.path == "/v1/systemone"
        assert drex.bodies()[0] == {
            "model": "drex-latest",
            "state": {"question": QUERY},
            "questions": {
                "p0": {"type": "noul", "instructions": f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\nAda won the race."},
                "p1": {"type": "noul", "instructions": f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\nThe library opens at 9."},
            },
        }

    def test_ranker_sends_its_own_client_name(self, drex):
        NaceRanker().run(query=QUERY, documents=_documents(0.5))
        headers = drex.requests[0].headers
        assert RANKER_CLIENT_NAME.startswith("nace-haystack-ranker/")
        assert headers["X-Nace-Client"] == RANKER_CLIENT_NAME
        assert headers["User-Agent"] == RANKER_CLIENT_NAME
        assert headers["X-Nace-Client"] != CLIENT_NAME

    def test_custom_instructions_and_meta_fields(self, drex):
        documents = [
            Document(content="Ada won.", meta={"title": "Race report", "year": 2026, "empty": "", "other": "x"}),
            Document(content=None, meta={"title": "No content"}),
            Document(content=None),
        ]
        NaceRanker(
            instructions="Is this relevant?",
            meta_fields_to_embed=["title", "year", "empty", "missing"],
            meta_data_separator=" | ",
        ).run(query=QUERY, documents=documents)
        questions = drex.bodies()[0]["questions"]
        assert questions["p0"]["instructions"] == "Is this relevant?\n\nPassage:\nRace report | 2026 | Ada won."
        # A document without content is still scored: only its metadata, or an empty passage
        assert questions["p1"]["instructions"] == "Is this relevant?\n\nPassage:\nNo content | "
        assert questions["p2"]["instructions"] == "Is this relevant?\n\nPassage:\n"

    def test_empty_documents_send_no_request(self, drex):
        ranker = NaceRanker()
        assert ranker.run(query=QUERY, documents=[]) == {"documents": []}
        assert asyncio.run(ranker.run_async(query=QUERY, documents=[])) == {"documents": []}
        assert drex.requests == []
        assert ranker._client is None

    def test_blank_query_is_refused(self, drex):
        with pytest.raises(ValueError, match="needs a query"):
            NaceRanker().run(query=" ", documents=_documents(0.5))
        assert drex.requests == []


class TestRanking:
    @pytest.mark.usefixtures("drex")
    def test_orders_by_probability_with_stable_ties(self):
        documents = _documents(0.2, 0.9, 0.5, 0.9, 0.1)
        ranked = NaceRanker().run(query=QUERY, documents=documents)["documents"]
        assert [d.content for d in ranked] == [documents[i].content for i in (1, 3, 2, 0, 4)]
        assert [d.score for d in ranked] == [0.9, 0.9, 0.5, 0.2, 0.1]

    @pytest.mark.usefixtures("drex")
    def test_returns_copies_and_leaves_inputs_alone(self):
        documents = _documents(0.3, 0.8)
        before = [(d.id, d.content, d.score, dict(d.meta)) for d in documents]
        ranked = NaceRanker().run(query=QUERY, documents=documents)["documents"]
        assert [(d.id, d.content, d.score, dict(d.meta)) for d in documents] == before
        assert all(r is not d for r in ranked for d in documents)
        assert ranked[0].id == documents[1].id

    @pytest.mark.usefixtures("drex")
    def test_top_k_init_and_run_override(self):
        documents = _documents(0.2, 0.9, 0.5)
        ranker = NaceRanker(top_k=2)
        assert [d.score for d in ranker.run(query=QUERY, documents=documents)["documents"]] == [0.9, 0.5]
        assert [d.score for d in ranker.run(query=QUERY, documents=documents, top_k=1)["documents"]] == [0.9]
        assert len(ranker.run(query=QUERY, documents=documents, top_k=10)["documents"]) == 3
        with pytest.raises(ValueError, match="top_k must be an integer > 0"):
            ranker.run(query=QUERY, documents=documents, top_k=0)
        with pytest.raises(ValueError, match="top_k must be an integer > 0"):
            ranker.run(query=QUERY, documents=documents, top_k=1.5)

    @pytest.mark.usefixtures("drex")
    def test_score_threshold_init_and_run_override(self):
        documents = _documents(0.2, 0.9, 0.5)
        ranker = NaceRanker(score_threshold=0.5)
        assert [d.score for d in ranker.run(query=QUERY, documents=documents)["documents"]] == [0.9, 0.5]
        assert [d.score for d in ranker.run(query=QUERY, documents=documents, score_threshold=0.95)["documents"]] == []
        assert [
            d.score for d in ranker.run(query=QUERY, documents=documents, top_k=1, score_threshold=0.1)["documents"]
        ] == [0.9]
        with pytest.raises(ValueError, match="between 0 and 1"):
            ranker.run(query=QUERY, documents=documents, score_threshold=2)


class TestChunking:
    COUNT = MAX_PASSAGES_PER_REQUEST * 2 + 3

    def _documents(self) -> list[Document]:
        # The last document is the most relevant, so ranking has to merge the batches
        return [Document(content=f"Passage {i} [{0.9 if i == self.COUNT - 1 else 0.1}]") for i in range(self.COUNT)]

    def _check(self, drex, ranked: list[Document]) -> None:
        assert MAX_PASSAGES_PER_REQUEST == 512
        assert [len(body["questions"]) for body in drex.bodies()] == [512, 512, 3]
        for body in drex.bodies():
            assert list(body["questions"]) == [f"p{i}" for i in range(len(body["questions"]))]
        assert len(ranked) == self.COUNT
        assert ranked[0].content == f"Passage {self.COUNT - 1} [0.9]"
        assert ranked[1].content == "Passage 0 [0.1]"

    def test_sync_splits_long_lists(self, drex):
        self._check(drex, NaceRanker().run(query=QUERY, documents=self._documents())["documents"])

    def test_async_splits_long_lists(self, drex):
        ranked = asyncio.run(NaceRanker().run_async(query=QUERY, documents=self._documents()))["documents"]
        self._check(drex, ranked)


def _question_bytes(document: Document) -> int:
    return len(f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\n{document.content}".encode())


class TestChunkRanges:
    def test_count_limit(self):
        assert chunk_ranges([1] * 512) == [range(512)]
        assert chunk_ranges([1] * 513) == [range(512), range(512, 513)]
        assert chunk_ranges([]) == []

    def test_byte_limit(self):
        sizes = [4_000] * 300
        chunks = chunk_ranges(sizes)
        assert len(chunks) >= 2
        assert [index for chunk in chunks for index in chunk] == list(range(300))
        assert all(sum(sizes[index] for index in chunk) <= MAX_PASSAGE_BYTES_PER_REQUEST for chunk in chunks)

    def test_oversize_passage_goes_alone_in_order(self):
        sizes = [10, 20, MAX_PASSAGE_BYTES_PER_REQUEST + 1, 30, 40]
        assert chunk_ranges(sizes) == [range(2), range(2, 3), range(3, 5)]

    def test_counts_bytes_not_characters(self):
        # "é" is two UTF-8 bytes, so 400,000 characters are 800,000 bytes: too big for one request with another
        documents = [Document(content="é" * 200_000), Document(content="é" * 200_000)]
        sizes = [_question_bytes(document) for document in documents]
        assert sum(len(f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\n{d.content}") for d in documents) < 600_000
        assert chunk_ranges(sizes) == [range(1), range(1, 2)]


class TestUnevenChunks:
    PROBABILITIES = (0.11, 0.42, 0.93, 0.24, 0.65, 0.36, 0.87, 0.58)
    # Padding so the requests split by size, unevenly: [0, 1], [2], [3, 4, 5], [6], [7]
    PADDING = (100, 100, 599_900, 10, 10, 10, MAX_PASSAGE_BYTES_PER_REQUEST + 5, 100)

    def _documents(self) -> list[Document]:
        return [
            Document(content=f"Passage {index} [{p}] " + "x" * pad)
            for index, (p, pad) in enumerate(zip(self.PROBABILITIES, self.PADDING, strict=True))
        ]

    def _check(self, drex, documents: list[Document], ranked: list[Document]) -> None:
        assert [len(body["questions"]) for body in drex.bodies()] == [2, 1, 3, 1, 1]
        sent = [question["instructions"] for body in drex.bodies() for question in body["questions"].values()]
        assert sent == [f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\n{d.content}" for d in documents]
        by_id = {document.id: document for document in documents}
        for document in ranked:
            # Every score belongs to its own document, wherever its request ended
            assert f"[{document.score}]" in by_id[document.id].content
        assert [d.score for d in ranked] == sorted(self.PROBABILITIES, reverse=True)

    def test_sync(self, drex):
        documents = self._documents()
        self._check(drex, documents, NaceRanker().run(query=QUERY, documents=documents)["documents"])

    def test_async(self, drex):
        documents = self._documents()
        ranked = asyncio.run(NaceRanker().run_async(query=QUERY, documents=documents))["documents"]
        self._check(drex, documents, ranked)


@pytest.mark.usefixtures("api_key")
class TestAsyncConcurrency:
    # Each document is about 300,000 bytes, so no two fit in one request: 20 requests
    COUNT = 20

    def _documents(self) -> list[Document]:
        return [Document(content=f"Passage {index} " + "x" * 300_000) for index in range(self.COUNT)]

    def _use(self, monkeypatch, handler) -> None:
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            ranker_module, "make_async_client", lambda o: make_async_client(o | {"transport": transport})
        )

    def test_at_most_eight_requests_in_flight(self, monkeypatch):
        in_flight = 0
        peak = 0
        sent = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, peak, sent
            sent += 1
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            questions = json.loads(request.content)["questions"]
            return httpx.Response(200, json={"answers": {q: {"type": "noul", "noul": 0.5} for q in questions}})

        self._use(monkeypatch, handler)
        ranked = asyncio.run(NaceRanker().run_async(query=QUERY, documents=self._documents()))["documents"]
        assert MAX_CONCURRENT_REQUESTS == 8
        assert sent == self.COUNT
        assert peak == MAX_CONCURRENT_REQUESTS
        assert len(ranked) == self.COUNT

    def test_first_failure_raises_and_sends_no_more(self, monkeypatch):
        sent: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            instructions = json.loads(request.content)["questions"]["p0"]["instructions"]
            sent.append(instructions)
            if "Passage 0 " in instructions:
                # Fails once the first eight requests are in flight
                await asyncio.sleep(0.01)
                return httpx.Response(402, json={"error": {"type": "payment_required", "message": "No funds"}})
            await asyncio.sleep(0.05)
            return httpx.Response(200, json={"answers": {"p0": {"type": "noul", "noul": 0.5}}})

        self._use(monkeypatch, handler)
        with pytest.raises(nace_sdk.NaceError, match="dashboard/billing"):
            asyncio.run(NaceRanker(max_retries=0).run_async(query=QUERY, documents=self._documents()))
        # Only the first eight started; the twelve still queued were never sent
        assert len(sent) == MAX_CONCURRENT_REQUESTS < self.COUNT


class TestAsync:
    def test_run_async_matches_run(self, drex):
        documents = _documents(0.2, 0.9, 0.5)
        ranker = NaceRanker(top_k=2)
        expected = ranker.run(query=QUERY, documents=documents)
        assert asyncio.run(ranker.run_async(query=QUERY, documents=documents)) == expected
        assert drex.requests[1].headers["X-Nace-Client"] == RANKER_CLIENT_NAME


class TestInvalidAnswers:
    @pytest.mark.parametrize(
        "answer",
        [
            {"type": "choice", "choice": "yes"},
            {"type": "noul", "noul": 1.5},
            {"type": "noul", "noul": "0.5"},
            {"type": "noul", "noul": True},
            {"type": "noul"},
        ],
    )
    def test_invalid_answer_raises(self, drex, answer):
        drex.answer = lambda _question: answer
        with pytest.raises(nace_sdk.NaceAPIResponseValidationError):
            NaceRanker().run(query=QUERY, documents=_documents(0.5))

    def test_missing_answer_raises(self, drex):
        drex.answer = lambda question: (
            None if question["instructions"].endswith("[0.6]") else {"type": "noul", "noul": 0.5}
        )
        with pytest.raises(nace_sdk.NaceAPIResponseValidationError):
            NaceRanker().run(query=QUERY, documents=_documents(0.5, 0.6))

    def test_invalid_answer_raises_async(self, drex):
        drex.answer = lambda _question: {"type": "noul", "noul": -0.1}
        with pytest.raises(nace_sdk.NaceAPIResponseValidationError):
            asyncio.run(NaceRanker().run_async(query=QUERY, documents=_documents(0.5)))

    @pytest.mark.usefixtures("api_key")
    def test_api_error_is_readable(self, monkeypatch):
        transport = httpx.MockTransport(
            lambda _request: httpx.Response(402, json={"error": {"type": "payment_required", "message": "No funds"}})
        )
        monkeypatch.setattr(ranker_module, "make_client", lambda o: make_client(o | {"transport": transport}))
        with pytest.raises(nace_sdk.NaceError, match="dashboard/billing"):
            NaceRanker(max_retries=0).run(query=QUERY, documents=_documents(0.5))


@pytest.mark.usefixtures("api_key")
class TestSerialization:
    def test_to_dict_from_dict_round_trip(self, monkeypatch):
        monkeypatch.setenv("OTHER_NACE_KEY", "other")
        ranker = NaceRanker(
            top_k=3,
            score_threshold=0.4,
            instructions="Is this relevant?",
            meta_fields_to_embed=["title"],
            meta_data_separator=" | ",
            model="drex-latest",
            api_key=Secret.from_env_var("OTHER_NACE_KEY"),
            api_base_url="https://drex.example.com",
            timeout=90.0,
            max_retries=5,
        )
        data = ranker.to_dict()
        assert data == {
            "type": COMPONENT_TYPE,
            "init_parameters": {
                "top_k": 3,
                "score_threshold": 0.4,
                "instructions": "Is this relevant?",
                "meta_fields_to_embed": ["title"],
                "meta_data_separator": " | ",
                "model": "drex-latest",
                "api_key": {"env_vars": ["OTHER_NACE_KEY"], "strict": True, "type": "env_var"},
                "api_base_url": "https://drex.example.com",
                "timeout": 90.0,
                "max_retries": 5,
            },
        }
        restored = component_from_dict(NaceRanker, data, name="ranker")
        assert restored.to_dict() == data
        assert restored.api_key.resolve_value() == "other"

    def test_pipeline_round_trip(self):
        pipeline = Pipeline()
        pipeline.add_component("ranker", NaceRanker(top_k=2))
        restored = Pipeline.loads(pipeline.dumps())
        assert restored.get_component("ranker").to_dict() == pipeline.get_component("ranker").to_dict()


class TestPipeline:
    def test_retriever_to_ranker(self, drex):
        from haystack.components.retrievers.in_memory import InMemoryBM25Retriever  # noqa: PLC0415
        from haystack.document_stores.in_memory import InMemoryDocumentStore  # noqa: PLC0415

        store = InMemoryDocumentStore()
        store.write_documents(
            [
                Document(content="The race report: Ada won the 2026 city race [0.95]"),
                Document(content="The race route runs along the harbour [0.3]"),
                Document(content="The race had 300 runners [0.6]"),
            ]
        )
        pipeline = Pipeline()
        pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=3))
        pipeline.add_component("ranker", NaceRanker(top_k=2, score_threshold=0.5))
        pipeline.connect("retriever.documents", "ranker.documents")
        result = pipeline.run({"retriever": {"query": "race"}, "ranker": {"query": QUERY}})
        assert [d.score for d in result["ranker"]["documents"]] == [0.95, 0.6]
        assert drex.bodies()[0]["state"] == {"question": QUERY}


EXAMPLE = Path(__file__).parents[1] / "examples" / "rerank_retrieval.py"


@pytest.mark.skipif(
    not EXAMPLE.is_file(), reason="Example scripts are repository-only, excluded from source distributions."
)
def test_rerank_example_keeps_the_passages_that_help(drex):
    example = runpy.run_path(str(EXAMPLE))
    drex.answer = lambda question: {
        "type": "noul",
        "noul": 0.97 if "within 30 days" in question["instructions"] else 0.2,
    }
    ranked = example["rerank"](example["build_pipeline"](), "How long do I have to return something for a refund?")
    assert [(d.meta["topic"], d.score) for d in ranked] == [("Returns", 0.97)]
    body = drex.bodies()[0]
    assert body["model"] == "drex-latest"
    assert body["questions"]["p0"]["instructions"].startswith(f"{DEFAULT_INSTRUCTIONS}\n\nPassage:\n")
