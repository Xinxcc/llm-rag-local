# RAG Service: on-prem or on Azure

A retrieval-augmented generation (RAG) API for question answering over a private document collection, with **one codebase and two deployment targets**:

| | `RAG_BACKEND=local` | `RAG_BACKEND=azure` |
| --- | --- | --- |
| Embeddings + generation | Ollama (`nomic-embed-text`, a small instruct model) | Azure OpenAI (`text-embedding-3-small`, `gpt-4.1-mini`) |
| Retrieval | Qdrant, vector search | Azure AI Search, **hybrid** (BM25 + vector, RRF fusion) |
| Runs on | Docker Compose on one machine; no data leaves it | Azure Container Apps, scales to zero |
| Auth to dependencies | local network | Microsoft Entra ID / managed identity, no keys in config |
| Observability | container logs | Application Insights (requests, dependency calls, latency) |

## Features

- **FastAPI** service: `/health`, `/ready`, `/ingest`, `/query`, protected by an API key.
- **Multi-format ingestion**: PDF, DOCX, Markdown, text; overlapping chunking with deterministic chunk IDs, so re-ingesting is idempotent. Batched embedding calls. Large sets run as a CLI job instead of an HTTP request.
- **Access-group filtering**: every chunk carries an `access_group`; retrieval is filtered so answers only use documents the caller may see. Re-ingesting a group with `replace_group` never touches other groups.
- **Grounded, cited answers**: the model must answer from numbered evidence and cite it, and must say so when the evidence is insufficient. If nothing matches, the model is not called at all.
- **Tests** for chunking, the pipeline (with in-memory fakes) and the API, run in CI.
- **Evaluation harness** (`eval/run_eval.py`): retrieval hit rate and MRR, citation rate, refusal on unanswerable questions, latency; used as a release gate after each deployment.
- **CI/CD**: GitHub Actions runs tests on every PR; on `main` it builds the image in ACR, rolls out a new Container Apps revision, smoke-tests and evaluates it. Azure login uses OIDC federation, so no Azure secret is stored in GitHub.

## Architecture

```
                         ┌──────────────────────────────────────┐
  client ── x-api-key ─▶ │ FastAPI  /ingest  /query  /ready      │
                         │   RagService (ingest, retrieve, answer)│
                         │   ── Embedder ── Generator ── Store ── │  ← interfaces (providers/base.py)
                         └─────────┬───────────────────┬─────────┘
                    local          │                   │          azure
          ┌────────────────────────┴──┐            ┌───┴───────────────────────────┐
          │ Ollama        Qdrant      │            │ Azure OpenAI   Azure AI Search │
          └───────────────────────────┘            └────────────────────────────────┘
```

Query flow: embed the question → retrieve top-k chunks for the caller's access group → build a prompt with numbered evidence → generate → return the answer, citations (file, page, score) and retrieval/generation timings.

Code layout (`backend/app`): `config.py` settings · `chunking.py` / `documents.py` loading and chunking · `providers/` the two backends behind one interface · `rag.py` pipeline · `main.py` API · `ingest.py` CLI.

## Run locally (on-prem)

```bash
cp .env.example .env              # set API_KEY, keep RAG_BACKEND=local
docker compose up -d --build
docker exec -it ollama ollama pull nomic-embed-text
docker exec -it ollama ollama pull gemma3:1b

# documents go under ./knowledge_sources, then:
curl -X POST localhost:8000/ingest -H "x-api-key: $API_KEY" -H "content-type: application/json" -d '{"replace_group": true}'
curl -X POST localhost:8000/query  -H "x-api-key: $API_KEY" -H "content-type: application/json" -d '{"query": "What is the refund policy?"}'
```

## Run on Azure

Prerequisites: an Azure subscription with Azure OpenAI available, Azure CLI (Azure Cloud Shell works).

```bash
export API_KEY=$(openssl rand -hex 32)
bash infra/deploy.sh                       # resource group, Azure OpenAI + 2 model deployments, AI Search (free),
                                           # ACR, Log Analytics, App Insights, Container Apps; prints the URL
# ingest from your machine, signed in with `az login` (no keys needed):
cd backend && pip install -r requirements.txt
RAG_BACKEND=azure AZURE_OPENAI_ENDPOINT=... AZURE_SEARCH_ENDPOINT=... \
  python -m app.ingest --dir ../knowledge_sources --group internal --replace

# CI/CD: let GitHub Actions deploy via OIDC, then set the variables it prints
RG=rg-rag-azure GH_REPO=<owner>/<repo> bash infra/github-oidc.sh
```

Cost: AI Search free tier, Container Apps within the monthly free grant when idle (scale to zero), model calls billed per token; a demo runs at a few euros. `az group delete -n rg-rag-azure` removes everything.

## Evaluate

```bash
cp eval/questions.example.jsonl eval/questions.jsonl   # then write 20-30 questions about your documents
python eval/run_eval.py --url <api-url> --key $API_KEY
```

## Tests

```bash
cd backend && pip install -r requirements-dev.txt && python -m pytest -q
```

## Design notes

- **Why one interface, two backends**: regulated clients often need on-prem; others prefer managed services. The pipeline, prompt and API are identical, so the choice is a deployment decision, not a rewrite.
- **Why hybrid retrieval on Azure**: pure vector search misses exact terms (product codes, names, numbers); BM25 alone misses paraphrases. AI Search fuses both rankings with RRF.
- **Why Container Apps**: a single stateless HTTP container with scale-to-zero and revisions; App Service would also work, AKS would be overhead for one service, and an Azure ML online endpoint is built for model scoring rather than an app that orchestrates several services.
- **Security**: managed identity + RBAC to Azure OpenAI and AI Search; API key compared in constant time; `subdir` is confined to the knowledge folder; retrieved text is treated as data in the prompt.

## Roadmap

- Infrastructure as code (Bicep) instead of the CLI script; traffic splitting between revisions.
- Semantic ranker, query rewriting, LLM-judged groundedness in the eval.
- Streaming responses; Azure AI Content Safety / prompt-shield on inputs.
- Incremental re-indexing from Blob Storage events.
