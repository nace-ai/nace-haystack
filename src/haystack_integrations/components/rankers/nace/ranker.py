# SPDX-FileCopyrightText: 2026-present Nace AI
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import nace_sdk
from haystack import Document, component, default_to_dict
from haystack.utils import Secret

from haystack_integrations.common.nace.client import (
    DEFAULT_MODEL,
    RANKER_CLIENT_NAME,
    bind_credentials,
    client_options,
    is_openrouter,
    make_async_client,
    make_client,
    provider_name,
    resolve_base_url,
)
from haystack_integrations.common.nace.concurrency import map_async
from haystack_integrations.common.nace.errors import readable_error
from haystack_integrations.common.nace.request import DrexResponse, build_call, require_answers

DEFAULT_INSTRUCTIONS = "Does this passage help answer the question?"

# Drex answers at most 512 questions per request, so longer document lists are split into several requests.
MAX_PASSAGES_PER_REQUEST = 512

# Drex also caps a whole request at 262,144 tokens on drex-max-v2 (about 4 UTF-8 bytes per token) and 4 MiB;
# 600,000 bytes of questions stays well inside both, with room for the query.
MAX_PASSAGE_BYTES_PER_REQUEST = 600_000

# The most requests `run_async` keeps in flight at once
MAX_CONCURRENT_REQUESTS = 8


def chunk_ranges(
    sizes: Sequence[int],
    max_count: int = MAX_PASSAGES_PER_REQUEST,
    max_bytes: int = MAX_PASSAGE_BYTES_PER_REQUEST,
) -> list[range]:
    """
    Splits passages into requests of at most `max_count` passages and `max_bytes` bytes, greedily and in order.

    A passage larger than `max_bytes` on its own gets a request to itself, so Drex answers or refuses it whole.

    :param sizes: The UTF-8 size in bytes of each passage's question.
    :param max_count: The most passages in one request.
    :param max_bytes: The most question bytes in one request.
    :returns: The index range of the passages in each request, in order.
    """
    chunks: list[range] = []
    start = 0
    total = 0
    for index, size in enumerate(sizes):
        if index > start and (index - start >= max_count or total + size > max_bytes):
            chunks.append(range(start, index))
            start, total = index, 0
        total += size
    if sizes:
        chunks.append(range(start, len(sizes)))
    return chunks


def _check_top_k(top_k: int | None) -> None:
    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0):
        msg = f"top_k must be an integer > 0, but got {top_k!r}"
        raise ValueError(msg)


def _check_score_threshold(score_threshold: float | None) -> None:
    if score_threshold is not None and not 0.0 <= score_threshold <= 1.0:
        msg = f"score_threshold must be between 0 and 1, but got {score_threshold}"
        raise ValueError(msg)


@component
class NaceRanker:
    """
    Ranks documents by Drex's probability that each one helps answer the query.

    Every document becomes one yes/no (`noul`) question about the query, and all of them are asked in one Drex
    request. Longer lists are split into several requests of up to 512 documents and 600,000 bytes of questions
    each; a single document larger than that is sent alone in its own request, untruncated, and Drex answers or
    refuses it. The documents are returned highest probability first, with that probability as their `score`;
    documents with the same probability keep their input order.

    Each passage gets its own probability of helping answer the query, so a `score_threshold` can keep five passages,
    one, or none. The other passages in the request and their order can shift a score slightly, so choose the
    threshold on representative queries and pin the model (for example `drex-max-v2`) if you rely on it.

    `run` sends the requests one after another, and a failed request loses the answers already received, which are
    still billed. `run_async` sends up to 8 at once and, when one fails, cancels the rest and raises its error.

    The text Drex reads for a document is its `content`, preceded by the values of `meta_fields_to_embed`, joined
    with `meta_data_separator`, as in Haystack's other rankers. A document without content is still sent (as an
    empty passage, or only its metadata) and scored, so every input document can be returned.

    ### Usage example

    ```python
    from haystack import Document

    from haystack_integrations.components.rankers.nace import NaceRanker

    ranker = NaceRanker(model="drex-latest", top_k=2)
    result = ranker.run(
        query="Who won the 2026 city race?",
        documents=[
            Document(content="The city library opens at 9 am."),
            Document(content="Ada won the 2026 city race in record time."),
            Document(content="The race started at the harbour."),
        ],
    )
    for document in result["documents"]:
        print(round(document.score, 2), document.content)
    # Illustrative output; probabilities vary:
    # 0.98 Ada won the 2026 city race in record time.
    # 0.21 The race started at the harbour.
    ```
    """

    def __init__(
        self,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
        meta_fields_to_embed: list[str] | None = None,
        meta_data_separator: str = "\n",
        model: str = DEFAULT_MODEL,
        api_key: Secret | None = None,
        api_base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        """
        Creates a NaceRanker.

        :param top_k:
            The maximum number of documents to return. If `None`, every document that passes `score_threshold` is
            returned.
        :param score_threshold:
            The lowest probability (0 to 1) a document needs to be returned. If `None`, no document is dropped.
        :param instructions:
            The yes/no question Drex answers about each document, given the query.
        :param meta_fields_to_embed:
            Names of metadata fields whose values are put before the document's content in the text Drex reads.
        :param meta_data_separator:
            The separator between the metadata values and the content.
        :param model:
            The Drex model to use. Defaults to `drex-latest`, an alias that moves to a newer Drex model on
            announced dates. If your pipeline relies on `score_threshold`, pin a model version such as
            `model="drex-max-v2"`.
        :param api_key:
            A provider key. Defaults to `NACE_API_KEY` on Nace production origins; required for custom hosts.
        :param api_base_url:
            Base URL of the API. If `None`, the `NACE_BASE_URL` environment variable is used, or
            `https://console.nace.ai` if it is unset.
        :param timeout:
            Timeout in seconds for each request attempt. If `None`, 60 seconds are used, because Drex may take up to
            55 seconds to answer.
        :param max_retries:
            Maximum number of retries after a failed request attempt. If `None`, the SDK default of 2 is used.
        :raises ValueError:
            If `top_k` is not an integer greater than 0, `score_threshold` is outside 0 to 1, or `instructions` is
            empty.
        """
        _check_top_k(top_k)
        _check_score_threshold(score_threshold)
        if not instructions or not instructions.strip():
            msg = "instructions must not be empty"
            raise ValueError(msg)

        self.top_k = top_k
        self.score_threshold = score_threshold
        self.instructions = instructions
        self.meta_fields_to_embed = meta_fields_to_embed or []
        self.meta_data_separator = meta_data_separator
        self.model = model
        self.api_key, self.api_base_url = bind_credentials(api_key, api_base_url)
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: nace_sdk.NaceClient | None = None
        self._async_client: nace_sdk.AsyncNaceClient | None = None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None

    def _client_options(self) -> dict[str, Any]:
        return client_options(
            self.api_key, self.api_base_url, self.timeout, self.max_retries, client_name=RANKER_CLIENT_NAME
        )

    def warm_up(self) -> None:
        """
        Creates the synchronous Nace client.
        """
        if self._client is None:
            self._client = make_client(self._client_options())

    async def warm_up_async(self) -> None:
        """
        Creates the asynchronous Nace client for the running event loop.
        """
        loop = asyncio.get_running_loop()
        if self._async_client_loop is not None and self._async_client_loop is not loop:
            # An async HTTP client belongs to the event loop it first ran on, so a new `asyncio.run` (a second
            # notebook cell, a second script run) needs a new client. The old one can't be closed from this loop.
            self._async_client = None
        if self._async_client is None:
            self._async_client = make_async_client(self._client_options())
        self._async_client_loop = loop

    def close(self) -> None:
        """
        Releases the synchronous Nace client.
        """
        if self._client is not None:
            self._client.close()
            self._client = None

    async def close_async(self) -> None:
        """
        Releases the asynchronous Nace client.
        """
        if self._async_client is not None:
            await self._async_client.aclose()
            self._async_client = None
            self._async_client_loop = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(
            self,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            instructions=self.instructions,
            meta_fields_to_embed=self.meta_fields_to_embed,
            meta_data_separator=self.meta_data_separator,
            model=self.model,
            api_key=self.api_key,
            api_base_url=self.api_base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _passage(self, document: Document) -> str:
        meta_values = [str(document.meta[key]) for key in self.meta_fields_to_embed if document.meta.get(key)]
        return self.meta_data_separator.join([*meta_values, document.content or ""])

    def _calls(self, query: str, documents: list[Document]) -> list[tuple[range, dict[str, Any]]]:
        # Built for every request before any is sent, so a bad model or base URL fails before anything is billed
        openrouter = is_openrouter(resolve_base_url(self.api_base_url))
        instructions = [f"{self.instructions}\n\nPassage:\n{self._passage(document)}" for document in documents]
        calls = []
        for chunk in chunk_ranges([len(text.encode("utf-8")) for text in instructions]):
            questions = {
                f"p{position}": {"type": "noul", "instructions": instructions[index]}
                for position, index in enumerate(chunk)
            }
            calls.append(
                (
                    chunk,
                    build_call({"question": query}, questions, model=self.model, images=None, openrouter=openrouter),
                )
            )
        return calls

    @staticmethod
    def _probabilities(response: DrexResponse, count: int) -> list[float]:
        question_ids = [f"p{index}" for index in range(count)]
        require_answers(response, question_ids, probabilities=question_ids)
        return [float(response.answers[question_id]["noul"]) for question_id in question_ids]

    def _readable(self, error: nace_sdk.NaceError) -> nace_sdk.NaceError:
        return readable_error(
            error, provider_name(resolve_base_url(self.api_base_url)), api_key=self.api_key.resolve_value()
        )

    def _prepare(
        self, query: str, documents: list[Document], top_k: int | None, score_threshold: float | None
    ) -> tuple[int | None, float | None]:
        _check_top_k(top_k)
        _check_score_threshold(score_threshold)
        if documents and not query.strip():
            msg = "NaceRanker needs a query to rank documents against"
            raise ValueError(msg)
        return (
            self.top_k if top_k is None else top_k,
            self.score_threshold if score_threshold is None else score_threshold,
        )

    @staticmethod
    def _ranked(
        documents: list[Document], probabilities: list[float], top_k: int | None, score_threshold: float | None
    ) -> list[Document]:
        # A stable sort, so ties keep the input order. Copies, so the caller's documents keep their own scores.
        order = sorted(range(len(documents)), key=lambda index: -probabilities[index])
        ranked = [
            replace(documents[index], score=probabilities[index])
            for index in order
            if score_threshold is None or probabilities[index] >= score_threshold
        ]
        return ranked[:top_k]

    @component.output_types(documents=list[Document])
    def run(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> dict[str, list[Document]]:
        """
        Ranks the documents by Drex's probability that each one helps answer the query.

        Long lists are sent as several requests, one after another. If one fails, the answers already received are
        lost, though those requests are billed.

        :param query:
            The query to rank the documents against.
        :param documents:
            The documents to rank. An empty list returns an empty list without a request.
        :param top_k:
            The maximum number of documents to return. Overrides the instance's `top_k` if given.
        :param score_threshold:
            The lowest probability a document needs to be returned. Overrides the instance's `score_threshold` if
            given.
        :returns:
            A dictionary with the following key:
            - `documents`: Copies of the documents, highest probability first, with the probability as `score`.
        :raises ValueError:
            If `top_k` is not an integer greater than 0, `score_threshold` is outside 0 to 1, or the query is empty.
        :raises nace_sdk.NaceError:
            If a request fails, or Drex does not return a probability for every document.
        """
        top_k, score_threshold = self._prepare(query, documents, top_k, score_threshold)
        if not documents:
            return {"documents": []}
        calls = self._calls(query, documents)
        self.warm_up()
        assert self._client is not None  # noqa: S101  # mypy: the client is created by warm_up above

        probabilities: list[float] = []
        for chunk, call in calls:
            try:
                response = self._client.system_one(**call)
            except nace_sdk.NaceError as error:
                raise self._readable(error) from error
            probabilities.extend(self._probabilities(response, len(chunk)))
        return {"documents": self._ranked(documents, probabilities, top_k, score_threshold)}

    @component.output_types(documents=list[Document])
    async def run_async(
        self,
        query: str,
        documents: list[Document],
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> dict[str, list[Document]]:
        """
        Asynchronously ranks the documents by Drex's probability that each one helps answer the query.

        This is the asynchronous version of the `run` method with the same parameters and return values. Long lists
        are sent as several requests, up to 8 at once; the first failure cancels the others and is raised.

        :param query:
            The query to rank the documents against.
        :param documents:
            The documents to rank. An empty list returns an empty list without a request.
        :param top_k:
            The maximum number of documents to return. Overrides the instance's `top_k` if given.
        :param score_threshold:
            The lowest probability a document needs to be returned. Overrides the instance's `score_threshold` if
            given.
        :returns:
            The same dictionary as `run`.
        """
        top_k, score_threshold = self._prepare(query, documents, top_k, score_threshold)
        if not documents:
            return {"documents": []}
        calls = self._calls(query, documents)
        await self.warm_up_async()
        assert self._async_client is not None  # noqa: S101  # mypy: the client is created by warm_up_async above
        client = self._async_client

        async def ask(chunk_call: tuple[range, dict[str, Any]]) -> list[float]:
            chunk, call = chunk_call
            try:
                response = await client.system_one(**call)
            except nace_sdk.NaceError as error:
                raise self._readable(error) from error
            return self._probabilities(response, len(chunk))

        # Up to MAX_CONCURRENT_REQUESTS at once; the first failure cancels the requests in flight, starts no
        # others, and is raised
        chunk_probabilities = await map_async(ask, calls, MAX_CONCURRENT_REQUESTS)
        probabilities = [probability for chunk in chunk_probabilities for probability in chunk]
        return {"documents": self._ranked(documents, probabilities, top_k, score_threshold)}
