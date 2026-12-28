# DocQA — cited retrieval and document question answering

**[Open live Streamlit demo](https://abhi-document-search.streamlit.app/)** · Try the sample handbook and retrieve ranked, cited excerpts.

A local Python application for asking questions about text PDFs and UTF-8 documents. The default mode retrieves relevant source excerpts offline. An optional Groq LLM mode turns those excerpts into a proposed answer and checks that its citations reference retrieved passages.

The original project used TF-IDF retrieval and the Groq API in a single interactive script. This revision retains that approach while separating ingestion, retrieval, generation and evaluation, adding an optional local dense-vector method and making the application testable without a paid API.

## Quick start

Python 3.11 or 3.12.

```bash
git clone https://github.com/AK-1809-TRIGGER/doc-qa.git
cd doc-qa
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

**Offline demo — no API key required:**

```bash
python app.py examples/handbook.txt --question "What is the membership fee?"
```

Expected behavior: ranked document excerpts, each labeled with a stable citation such as `[p1:c1]` (page 1, chunk 1). The example is fictional. Offline retrieval is **evidence**, not an AI-generated answer.

Interactive mode (the original entry point still works):

```bash
python app.py
```

Enter a PDF or TXT path, then a question; type `quit` to exit. Use `--chunk-size`, `--overlap`, `--top-k`, `--min-score` or `--retriever lsa` to experiment. LSA needs at least two text chunks and sufficient unique vocabulary.

**Optional Groq generation:**

Copy `.env.example` to `.env` and set `GROQ_API_KEY`. Model selection can be changed with `GROQ_MODEL` (the default is `llama-3.3-70b-versatile`, subject to provider availability). Do not commit secrets or submit sensitive documents to a hosted model without permission.

```bash
python app.py examples/handbook.txt --mode groq --question "What is the membership fee?"
```

Groq is only initialized in this mode. No request is made when retrieval finds no eligible evidence. The generated answer must cite retrieved IDs; an unknown or missing citation is rejected. **Citation validation does not establish factual correctness**: a model may still attach a valid citation to an unsupported statement. Hosted generation was not exercised in the offline tests.

## Interactive Streamlit demo (free Community Cloud ready)

The public demo uses the same local TF-IDF/LSA retriever and stable page/chunk IDs.
It includes a fictional **six-page, text-based PDF** generated from the evaluation fixture,
example questions, ranked source excerpts and no-evidence handling. It requires no secrets or external model API.

Run locally from the repository root (Python 3.12):

```bash
python -m pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
python -m unittest discover -s demo/tests -v
```

Community Cloud deployment configuration:

- Repository: `AK-1809-TRIGGER/doc-qa`
- Branch: `main`
- Entrypoint: `demo/streamlit_app.py`
- Python: 3.12; dependencies: `demo/requirements.txt`
- Do not add API secrets. This is the offline retrieval mode.

The public UI supports the bundled PDF and optional non-sensitive UTF-8 text
uploads (128 KiB, 60,000 characters, 128 chunks). Arbitrary PDF uploads are disabled
in this shared demo; use the local CLI for them. Text inputs are sent to the Streamlit
server, not an LLM service, and the app avoids persistent storage and shared caches.
Do not upload confidential or personal data. This is a bounded educational demo,
not an authenticated document-processing service or production availability guarantee.
Evidence scores are similarity scores, not answer correctness.



## Local REST API demo

```bash
python serve.py
```

Open **http://127.0.0.1:8000/docs** for the interactive OpenAPI interface. Example request:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"document":"Annual membership costs 300 rupees.","question":"membership costs"}'
```

The endpoint returns retrieval status, IDs, scores and evidence excerpts. It accepts text in JSON and does not call an LLM. PDF ingestion remains in the CLI. This starts a loopback-only local development service, with no credentials needed. Protected mode is required for containers/network deployment and is not a multi-user identity system.

A Dockerfile is supplied for local packaging:

```bash
docker build -t docqa .
# Securely set an ephemeral token in the caller shell first.
export DOCQA_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker run --rm --read-only --memory=1g --cpus=1 \
  -p 127.0.0.1:8000:8000 --env DOCQA_API_TOKEN docqa
```

Container requests to /query require the same token via X-DocQA-Token. /health carries no data for runtime probes. The image uses a non-root user, one worker, dynamic PORT, API-only dependencies and resource safeguards. The Docker recipe and CI workflow are provided for reproducibility; no container build, production cloud deployment or CI execution is claimed here.

**[Cloud deployment guide](docs/CLOUD_DEPLOYMENT.md)** provides an AWS ECR / ECS Fargate task template, Google Cloud Run / Artifact Registry commands, private/authenticated access, secrets, health probes, cost warnings and cleanup. These cloud procedures are prepared, not deployed.

## Architecture

```text
PDF / TXT
   │
   ▼  pypdf / UTF-8
Page text → overlapping word chunks with page + chunk IDs
   │
   ▼
TF-IDF sparse vectors ─────── optional TruncatedSVD → LSA dense vectors
   │                           │
   └───────── cosine retrieval ┘
                  │  minimum score / OOV checks
                  ▼
          ranked source excerpts
                  │
          optional Groq LLM + citation-ID validation
```

- **TF-IDF:** unigram/bigram term vectors, lexical relevance, cosine similarity. Default for transparency and speed.
- **LSA:** scikit-learn truncated SVD over the same document-term matrix creates an offline dense vector space (up to 64 dimensions), then cosine similarity ranks passages. This is *not* a neural embedding model, FAISS, or a vector database. Small corpora offer limited latent structure.
- **Grounding:** stable source IDs carry through retrieval, prompts and validation. Low scores or all-out-of-vocabulary questions can produce a no-evidence response. Similarity scores are not calibrated confidence.
- **Error handling:** unsupported file types, unreadable, oversized or empty files, image-only/encrypted PDFs, invalid chunk or query settings and missing cloud credentials are handled explicitly.

## Reproducible evaluation

```bash
python -m unittest discover -s tests -v
python -m eval.run --retriever tfidf
python -m eval.run --retriever lsa
# Machine-readable per-query results:
python -m eval.run --retriever tfidf --json
```

The checked-in fixture contains six fictional document pages and ten manually labeled questions (seven answerable and three unanswerable). The following scores were measured locally using Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0; they are **not** real customer data or production results.

| Retriever | Recall@3 | MRR@3 | No-evidence rate on 3 unanswerable questions |
|---|---:|---:|---:|
| TF-IDF (min cosine 0.08) | 6/7 = 0.857 | 0.857 | 2/3 = 0.667 |
| LSA (min cosine 0.35) | 6/7 = 0.857 | 0.857 | 2/3 = 0.667 |

- Recall@3 = proportion of annotated evidence recovered in the top 3, averaged over answerable queries.
- MRR@3 = mean inverse rank of first relevant evidence (0 when no relevant hit).
- Unanswerable abstention = fraction of unanswerable queries returning no excerpts.
- Both methods missed an out-of-vocabulary paraphrase about borrowing items. Both returned library passages for an unanswerable founder question. This shows why retrieval alone cannot verify answerability and why a stronger semantic retriever and a larger held-out evaluation set would be useful.
- No significant performance advantage is claimed for LSA on this tiny fixture. These are retrieval metrics, not LLM answer accuracy.

## Project layout

```text
app.py                    CLI entry point
api.py                    FastAPI retrieval endpoint
serve.py                  Portable Uvicorn entry point with runtime PORT
healthcheck.py            HTTP health probe
docqa/api_security.py      Access guard and request/concurrency limits
docqa/retrieval.py        PDF/TXT ingestion, overlapping chunks, retrieval
docqa/answer.py           Optional Groq generation + citation validation
examples/handbook.txt     Fictional offline demo
eval/fixture.json         Labeled synthetic queries and evidence
eval/run.py               Recall, MRR and abstention evaluator
tests/test_docqa.py       Unit, PDF, provider-mock, API and CLI tests
demo/streamlit_app.py     Offline interactive demo (public-safe sample PDF / TXT)
demo/tests/              Streamlit interaction and resource-bound tests
.github/workflows/test.yml  Proposed offline checks on push / pull request
Dockerfile                Non-root protected API container recipe
deploy/aws/                ECS Fargate task template and local renderer
docs/CLOUD_DEPLOYMENT.md   AWS and Google Cloud Run deployment preparation
```

The original demo recording is preserved; it shows the earlier version of the interactive app.

## Limitations and next steps

- pypdf extracts embedded text only; scanned documents need OCR.
- Lexical/LSA retrieval can miss synonyms and return relevant-looking but insufficient passages. The score threshold is a heuristic rather than calibrated confidence.
- A bracketed source ID does not prove a generated answer is true. The prompt discourages document-level prompt injection, but cannot guarantee resistance.
- The implementation is per-request / in-memory. It is not a scalable vector database, access-controlled SaaS or live production system. Public deployment would need authentication, rate/size limits, sandboxed PDF handling, secret management and monitoring.
- Next: compare pretrained dense embeddings against the sparse baseline on a larger held-out annotation set; measure citation support by human review and introduce cost/latency measurements only when a hosted API has actually been tested.
