<p>
  <a href="https://nace.ai"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nace-ai/nace-haystack/f132af39032d7ec08180d97a7768f574ff098a7c/assets/nace-dark.svg">
    <img src="https://raw.githubusercontent.com/nace-ai/nace-haystack/f132af39032d7ec08180d97a7768f574ff098a7c/assets/nace-light.svg" alt="Nace AI" height="56" align="middle">
  </picture></a>
  &nbsp;&nbsp; + &nbsp;&nbsp;
  <a href="https://haystack.deepset.ai"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/nace-ai/nace-haystack/f132af39032d7ec08180d97a7768f574ff098a7c/assets/haystack-dark.png">
    <img src="https://raw.githubusercontent.com/nace-ai/nace-haystack/f132af39032d7ec08180d97a7768f574ff098a7c/assets/haystack-light.png" alt="Haystack by deepset" height="56" align="middle">
  </picture></a>
</p>

# Drex for Haystack

[![CI](https://img.shields.io/github/actions/workflow/status/nace-ai/nace-haystack/ci.yml?branch=main&label=CI&logo=github)](https://github.com/nace-ai/nace-haystack/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/nace-ai/nace-haystack/blob/main/LICENSE.txt)

[Drex](https://console.nace.ai/docs) decision-model components for
[Haystack](https://github.com/deepset-ai/haystack), deepset's open-source Python framework for AI pipelines,
agents, and retrieval-augmented generation (RAG). Maintained by [Nace AI](https://nace.ai).

Haystack connects components for tasks such as retrieving documents, calling models, and routing results. This
package adds Drex decisions and evaluators to those pipelines. Start with the
[Haystack documentation](https://docs.haystack.deepset.ai/docs/intro) if you are new to the framework.

Drex models don't generate text. They answer typed questions about a text, JSON or images in one request and return
calibrated probabilities:

- `choice` picks one label from a set of options,
- `score` rates the input on ordered levels,
- `noul` gives the probability that a yes/no statement is true.

This package brings them to Haystack pipelines:

| Component | What it does |
| --- | --- |
| `NaceTextRouter` | Routes a text (and optional images) to one output per label, with a `low_confidence` fallback |
| `NaceDocumentClassifier` | Answers questions about each document and stores the answers in its metadata |
| `NaceRanker` | Ranks retrieved documents by the probability that each one helps answer the query |
| `NaceFaithfulnessEvaluator` | Judges whether answers are supported by their contexts, like Haystack's `FaithfulnessEvaluator` |
| `NaceContextRelevanceEvaluator` | Judges whether retrieved contexts help answer the question, like `ContextRelevanceEvaluator` |

The router and classifier mirror deepset's
[`typesafe-haystack` integration](https://github.com/deepset-ai/haystack-core-integrations/tree/main/integrations/typesafe)
for Jev, so a Jev pipeline switches to Drex
with a few edits (see [Switching from TypeSafe](#switching-from-typesafe)).

## Installation

Python 3.11 or later is required. Install the published package in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install nace-haystack
```

Create an API key at [console.nace.ai](https://console.nace.ai), then set it in your shell:

```bash
export NACE_API_KEY="your-nace-api-key"
# Windows PowerShell: $env:NACE_API_KEY="your-nace-api-key"
```

The examples below call the hosted Drex API and consume your account's credit. Keep the key out of source code and
notebook outputs. See [pricing](https://console.nace.ai/docs/drex/reference/pricing) for current rates.

## Usage

### Quickstart: route one request

Save this snippet as `route_text.py` and run `python route_text.py` in the environment above. This example uses
`drex-latest`, which currently points at `drex-max-v2` and reads text and images.

```python
from haystack_integrations.components.routers.nace import NaceTextRouter

router = NaceTextRouter(
    model="drex-latest",
    labels={
        "billing": "Payments, invoices, refunds and charges",
        "technical": "Bugs, crashes and errors in the product",
    },
    instructions="Which team should handle this support request?",
    min_confidence=0.6,
    include_probabilities=True,
)

print(router.run(text="I was charged twice for my subscription."))
# Illustrative output; probabilities vary:
# {'billing': 'I was charged twice for my subscription.',
#  'probabilities': {'type': 'choice', 'choice': 'billing', 'confidence': 0.97,
#                    'probabilities': {'billing': 0.97, 'technical': 0.03}}}
```

Texts whose answer is less confident than `min_confidence` go to the `low_confidence` output, for a fallback such
as an LLM or a person. With `include_probabilities=True`, a `probabilities` output carries the full answer, so
thresholds stay in your pipeline.

`choice` is the selected label, `confidence` is its probability, and `probabilities` contains every label's
probability. A result of 0.97 is not a guarantee that the decision is correct. The 0.6 threshold is an example:
choose your threshold using representative labeled inputs and the cost of a wrong route. Raise it when uncertain
requests should go to review more often. Low confidence uses the fallback output; API failures raise an error
rather than automatically using that output.

### Connect the decision to a complete pipeline

[Run the routing example](https://github.com/nace-ai/nace-haystack/blob/main/examples/route_with_fallback.py) to see
all three outputs connected to downstream handlers:

```text
support request → Drex router → billing handler
                             → technical handler
                             → human-review handler (below the confidence threshold)
```

The example uses `Pipeline.add_component` and `Pipeline.connect`. Only the selected handler runs; it returns a
`ticket` record naming its queue, alongside the original Drex probabilities. It does not send emails or create real
tickets. Replace the handlers with your own actions in an application. The ambiguous sample may take different
routes on different runs, depending on its confidence.

The scripts and notebook use files from this repository, which are not installed by `pip install nace-haystack`.
Clone the repo and run the example from its root:

```bash
git clone https://github.com/nace-ai/nace-haystack.git
cd nace-haystack
python examples/route_with_fallback.py
```

### Classify documents

```python
from haystack import Document

from haystack_integrations.components.classifiers.nace import NaceDocumentClassifier

classifier = NaceDocumentClassifier(
    model="drex-latest",
    questions={
        "department": {
            "type": "choice",
            "instructions": "Which department should handle this ticket?",
            "criteria": {"billing": None, "technical": None, "sales": None},
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": ["can wait", "this week", "today"],
        },
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    },
)

result = classifier.run(documents=[Document(content="I was charged twice, please refund me today.")])
print(result["documents"][0].meta["nace"]["department"])
# {'type': 'choice', 'choice': 'billing', 'confidence': 0.97, 'probabilities': {...}}
```

Each document is one request carrying every question, with up to `max_workers` requests (default 3) at once.
Documents that can't be classified are returned in `failed_documents` with the reason in
`meta["classification_error"]`.

### Rank retrieved documents

`NaceRanker` reranks the documents a retriever returns. For each document, Drex answers one yes/no question, "Does
this passage help answer the question?", and the ranker returns the documents highest probability first, with that
probability as their `score`:

```python
from haystack import Document, Pipeline
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.document_stores.in_memory import InMemoryDocumentStore

from haystack_integrations.components.rankers.nace import NaceRanker

store = InMemoryDocumentStore()
store.write_documents(
    [
        Document(content="Items can be returned for a full refund within 30 days of delivery."),
        Document(content="A refund reaches your card 5 to 10 business days after we receive the item."),
        Document(content="Gift cards can't be exchanged for cash or returned for a refund."),
    ]
)

pipeline = Pipeline()
pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store, top_k=10))
pipeline.add_component("ranker", NaceRanker(model="drex-latest", top_k=3, score_threshold=0.5))
pipeline.connect("retriever.documents", "ranker.documents")

query = "How long do I have to return something for a refund?"
result = pipeline.run({"retriever": {"query": query}, "ranker": {"query": query}})
for document in result["ranker"]["documents"]:
    print(f"{document.score:.2f} {document.content}")
# Illustrative output; probabilities vary:
# 0.99 Items can be returned for a full refund within 30 days of delivery.
```

All the documents are asked about in one Drex request. Longer lists are split into several requests of up to 512
documents and 600,000 bytes of questions each; a single document larger than that is sent alone in its own request,
untruncated, and Drex answers or refuses it. `run` sends the requests one after another, so a failed request loses
the answers already received, which are still billed; `run_async` sends up to 8 at once and, when one fails,
cancels the rest and raises its error.

Each passage gets its own probability of helping answer the query, so a `score_threshold` can keep five passages,
one, or none: documents below it are dropped, and a query nothing answers well can return fewer than `top_k`
documents. The other passages in the request and their order can shift a score slightly, so choose the threshold on
representative queries and pin the model (for example `drex-max-v2`) if you rely on it. The default model,
`drex-latest`, is an alias that moves to a newer Drex model on announced dates. `top_k` and `score_threshold` can
also be passed to `run` for one query.

Documents with the same probability keep the retriever's order. The ranker returns copies of the documents, so the
retriever's scores on the input documents are left alone. A document without `content` is still scored, as an empty
passage, and returned like any other. `meta_fields_to_embed` puts metadata values (such as a title) before the
content in the text Drex reads, joined with `meta_data_separator`, as in Haystack's other rankers; `instructions`
changes the yes/no question. An API error, or a response without a probability for every document, raises.

The [rerank example](https://github.com/nace-ai/nace-haystack/blob/main/examples/rerank_retrieval.py) runs this
pipeline over a small synthetic help-centre knowledge base: `python examples/rerank_retrieval.py`.

### Evaluate RAG answers

```python
from haystack_integrations.components.evaluators.nace import NaceFaithfulnessEvaluator

evaluator = NaceFaithfulnessEvaluator(model="drex-latest")
result = evaluator.run(
    questions=["Who won the race?"],
    contexts=[["Ada won the 2026 city race."]],
    predicted_answers=["Ada won the race."],
)
print(result["score"], result["individual_scores"])
```

Both evaluators take the same inputs and return the same outputs (`score`, `individual_scores`, `results`, `meta`) as
Haystack's built-in LLM evaluators. Each item is one Drex request, and its score is the probability that the answer
is faithful (or that the contexts are relevant). `score` is the mean over the successful items, while
`individual_scores` keeps one value per item. If you set `raise_on_failure=False`, a failed item is NaN and is
excluded from the mean; check `results` for errors before using an aggregate.

To evaluate retrieval before generating an answer:

```python
from haystack_integrations.components.evaluators.nace import NaceContextRelevanceEvaluator

evaluator = NaceContextRelevanceEvaluator(model="drex-latest")
result = evaluator.run(
    questions=["Who won the race?"],
    contexts=[["Ada won the 2026 city race."]],
)
print(result["score"], result["individual_scores"])
```

### Run the full support-email example and cookbook

The [support-email pipeline](https://github.com/nace-ai/nace-haystack/blob/main/examples/support_email_pipeline.py)
classifies eight synthetic emails into document metadata, filters refund requests, routes emails and an invoice
image, and checks draft replies against a refund policy. From the cloned repository root:

```bash
python -m pip install pillow
python examples/support_email_pipeline.py
```

Pillow draws the synthetic invoice and shrinks large images. The example generates its own invoice file, so you do
not need to upload a customer document.

The [cookbook notebook](https://github.com/nace-ai/nace-haystack/blob/main/notebooks/nace_haystack_cookbook.ipynb)
walks through the same workflow step by step. Launch Jupyter from the shell where `NACE_API_KEY` is set:

```bash
python -m pip install pillow jupyterlab
python -m jupyterlab notebooks/nace_haystack_cookbook.ipynb
```

Select the virtual environment's Python kernel. The notebook reads sample files from the checkout; run it from the
repository root or the `notebooks/` directory.

## Documents (NDI)

Three components bring [Nace Document Intelligence](https://console.nace.ai/docs) (NDI) to Haystack: they parse
files into Markdown, fill a JSON Schema from them, and answer questions over a workspace of ingested files. NDI is
cloud only: every source you pass is sent to the Nace API.

A source is a file path, a `ByteStream`, or an `https://` URL string, which NDI downloads itself. An `https://`
source must end in a file name with an extension (for example `.pdf`), because NDI picks its parser from it; a URL
without one is refused. Local files are uploaded into your Nace workspace for the job; after each run, the uploaded
file and the job are deleted again, also when the job fails. Zero-retention accounts must use `https://` URL
sources, because their NDI refuses an upload.

One case stands outside that cleanup: when NDI answers a create with `503 job_pending`, the job may have been
accepted while its id is not known, so it cannot be deleted. The raised error then carries the create's
idempotency key: send the same request to `nace-sdk` with it to resume the job, and delete the job it returns.

A create whose response is lost — the request times out after NDI accepted it — can equally leave a job running,
and be billed once. `nace-sdk` mints a fresh idempotency key for every call and its timeout errors carry none, so
such a job cannot be resumed by key: find it with `client.jobs.list()` from `nace-sdk`, or in the Nace console, and
delete it there.

The metadata of a URL source keeps only the URL's scheme, host and path: the signature of a presigned URL never
reaches a serialized Document. Errors never expose the API key, also when a gateway echoes it back, and the three
components refuse a `job_timeout` that is not a finite number greater than 0.

The `job_timeout` of the three components bounds the wait for a job: a create's hold and request timeout, and every
job read's hold and HTTP timeout, are capped to the budget left where the SDK allows (the SDK enforces a minimum create hold and HTTP timeout, so with a very small budget the first request can outlast it). The bound is best-effort: a request already in
flight, an SDK retry, or the cleanup after a timeout can run slightly past the deadline.

`NaceDocumentConverter` turns each file into one Document with the Markdown NDI produced, or into one Document per
page or section with `chunking=`:

```python
from haystack_integrations.components.converters.nace import NaceDocumentConverter

converter = NaceDocumentConverter()
result = converter.run(sources=["invoice.html"])
print(result["documents"][0].content)
# '# Invoice INV-1042 ...'
```

`NaceDocumentExtractor` fills a JSON Schema from each file. The Document's `content` is the extracted data as JSON,
and `meta["extraction"]` keeps it with NDI's per-field report:

```python
from haystack_integrations.components.extractors.nace import NaceDocumentExtractor

extractor = NaceDocumentExtractor(
    schema={"type": "object", "properties": {"invoice_number": {"type": "string"}}, "required": ["invoice_number"]}
)
result = extractor.run(sources=["invoice.html"])
print(result["documents"][0].meta["extraction"]["data"])
# {'invoice_number': 'INV-1042'}
```

`NaceWorkspaceSearch` answers one question over a workspace's ingested files with Drex Search. It is not a retriever
and returns no scores: it returns a `GeneratedAnswer` whose documents are the evidence quotes the answer cites. The
workspace must already exist and its files must be ingested, in the console or with nace-sdk:

```python
from haystack_integrations.components.connectors.nace import NaceWorkspaceSearch

search = NaceWorkspaceSearch(workspace_id="11111111-1111-1111-1111-111111111111")
result = search.run(query="What is the total of invoice INV-1042?")
print(result["answers"][0].data, result["answers"][0].documents[0].content)
# 'The total of invoice INV-1042 is $284.00.' 'Total: $284.00'
```

## Models

The default model is `drex-latest`, an alias for the newest Drex model, currently `drex-max-v2` (Drex Max v2), which
reads text, JSON and images. Drex moves the alias to a newer model on announced dates, and a new model can shift
probabilities, so **pin a model version such as `model="drex-max-v2"` in production** if your pipeline relies on
thresholds.

Retired IDs, such as `drex-max-v1.2` (retired 2026-12-19), `drex-max-v1.1` and `drex-v2.0`, are still accepted, and
Drex answers them with `drex-max-v2`. See
[Drex's limits](https://console.nace.ai/docs/drex/reference/limits) for questions per request and state sizes.
Any model ID is sent as given, so new Drex models work without a new release of this package.

## Images

The router and the evaluators take images: `ImageContent`, `ByteStream`, or files uploaded to Drex with nace-sdk
(`client.documents.upload(...)`). Prompts refer to them as "Image 1", "Image 2" and so on.

```python
from haystack.dataclasses import ImageContent

from haystack_integrations.components.routers.nace import NaceTextRouter

router = NaceTextRouter(
    model="drex-latest",
    labels={"invoice": "A bill or invoice", "receipt": "A proof of payment", "other": None},
    instructions="What kind of document is Image 1?",
)
router.run(text="A customer attached a scan.", images=[ImageContent.from_file_path("scan.jpg")])
```

Images too big to send in one request are shrunk automatically, with a logged warning. Drex Max reads images at about
1.6 megapixels (1,638,400 pixels), and an image is never shrunk below about 1 megapixel: if the text leaves too little
room for the images, you get a clear error instead of a blurry image. Photos are turned upright using their EXIF
orientation before shrinking. Shrinking needs `pip install pillow`; to skip it, downscale earlier with
`ImageFileToImageContent(size=(2048, 2048))` or `PDFToImageContent(size=(2048, 2048))`. PDFs must be converted to
images first.

## Other backends

Set `api_base_url` and an explicit provider key to use Drex through [OpenRouter](https://openrouter.ai) or another
TypeSafe-compatible host. OpenRouter takes inline images only.

```python
from haystack.utils import Secret
from haystack_integrations.components.routers.nace import NaceTextRouter

router = NaceTextRouter(
    labels=["billing", "technical"],
    model="nace-ai/drex-max-v2",
    api_base_url="https://openrouter.ai/api/v1",
    api_key=Secret.from_env_var("OPENROUTER_API_KEY"),
)
```

Set `OPENROUTER_API_KEY` in your environment before running the router. Use a separate provider environment
variable for other hosts; `NACE_API_KEY` is reserved for Nace's production API. Custom destinations require an
explicit `api_key`, and an empty key is refused before a request is sent. Ambient Vercel bypass headers are
removed from requests to other providers, and redirects to a different origin are refused.

The base URL is resolved when the component is constructed, then saved with the pipeline. Changing
`NACE_BASE_URL` later does not redirect an existing component. To change providers in a saved pipeline, update
both its base URL and its provider key reference. Older saved pipelines that send `NACE_API_KEY` to a custom
host must switch to a separate provider key reference before loading.

## Errors and retries

Requests that hit a rate limit (429) or an overloaded model (529) are retried, waiting as long as Drex asks. Other
errors are raised as nace-sdk's error classes with a readable message. The `message` is capped at 500 characters,
with space reserved for recovery guidance. The SDK adds the status and request ID when rendering the exception;
the original structured body and issues remain available for inspection. For example:

```text
422 from Drex: the request is invalid
  questions.department.criteria: must have at least 2 labels
```

## Switching from TypeSafe

The router and classifier take the same parameters and produce the same outputs as `TypeSafeTextRouter` and
`TypeSafeDocumentClassifier`.

In Python code that uses Jev's default model, change the import, the class name and the API key:

```diff
-from haystack_integrations.components.routers.typesafe import TypeSafeTextRouter
+from haystack_integrations.components.routers.nace import NaceTextRouter

-router = TypeSafeTextRouter(labels=..., min_confidence=0.6)
+router = NaceTextRouter(labels=..., min_confidence=0.6)
```

```diff
-export TYPESAFE_API_KEY=...
+export NACE_API_KEY=...
```

The classifier writes answers to `meta["nace"]` by default. If your code reads `meta["typesafe"]` (in a filter or a
`MetadataRouter` rule, for example), pass `metadata_field="typesafe"` to keep the old key.

Questions built with `typesafe_sdk` objects (`Choice`, `Score`, `Noul`) work as they are; you can switch them to
`nace_sdk`'s classes of the same names when convenient. Where your code catches `TypeSafeError`, catch
`nace_sdk.NaceError` instead.

In a saved YAML pipeline, make three edits per component:

```diff
-    type: haystack_integrations.components.routers.typesafe.text_router.TypeSafeTextRouter
+    type: haystack_integrations.components.routers.nace.text_router.NaceTextRouter
...
-        - TYPESAFE_API_KEY
+        - NACE_API_KEY
...
-      model: jev-latest
+      model: drex-latest
```

The classifier's type becomes `haystack_integrations.components.classifiers.nace.document_classifier.NaceDocumentClassifier`.
A saved pipeline keeps `metadata_field: typesafe`, so answers stay where your filters read them. Model names aren't
translated: Drex rejects `jev-latest` with a message listing its models.

Drex's own guide covers the API side: [Migrate from TypeSafe](https://console.nace.ai/docs/drex/guides/migrate-from-typesafe).

## License

Apache-2.0

The router, document classifier and their tests are adapted from deepset's Apache-2.0-licensed
[`typesafe-haystack` integration](https://github.com/deepset-ai/haystack-core-integrations/tree/main/integrations/typesafe).
The original deepset copyright notices are retained alongside Nace's notices for its modifications.
