## Quantanite Multi-Agent Ticket Automation

Local multi-agent workflow that ingests SOP docs, performs rule-based triage, drafts responses with a local llama-cpp LLM (plus deterministic fallback), and audits safety before auto-sending.

### Requirements

1. Set the model path (optional but recommended):

```bash
export LOCAL_LLM_MODEL_PATH="/Users/swethankreddy/Downloads/Phi-3-mini-4k-instruct-q4.gguf"
```

2. Install Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All dependencies are local-friendly; no OpenAI SDKs are required.

### Running the Demo

```bash
python demo.py
```

What happens:

- Ingestor cleans the SOP docs under `sample_docs/`, removes obvious PII, and saves chunk metadata in `data/`.
- FAISS embeddings are rebuilt on first run; subsequent runs reuse the cached index unless SOP files change.
- Each ticket from `sample_tickets.json` runs through triage → responder → auditor.
- Results are saved to `results/run_results.json` and a short console summary is printed.

### Running the UI

Launch the Streamlit dashboard to trigger runs and inspect outputs visually:

```bash
streamlit run ui_app.py
```

You can rerun the pipeline from the button in the app, inspect per-ticket drafts, citations, auditor decisions, and see whether the local LLM or fallback produced the reply.

### Local LLM & Fallback

- If `LOCAL_LLM_MODEL_PATH` is set and `llama-cpp-python` can load the GGUF/GGML file, responses are generated via `llama.create()`.
- If the model import or load fails, the system emits a deterministic `(Local-LLM simulated)` draft that concatenates the top retrieved knowledge chunks. This keeps the workflow testable without a model.

### Project Layout

- `agents.py` — Ingestor, Triage, Responder (RAG + llama), and Auditor agents.
- `vectors.py` — SentenceTransformer embeddings + FAISS index helpers.
- `utils_llm.py` — Local llama loader and fallback logic.
- `pipeline.py` — Shared orchestration logic for CLI and UI.
- `demo.py` — Command-line entry point that prints a summary of each run.
- `ui_app.py` — Streamlit dashboard to run the workflow and review results.
- `sample_docs/` — SOP references used for retrieval.
- `sample_tickets.json` — Three sample tickets for evaluation.
- `data/` — Generated metadata, chunks, and FAISS index file.
- `results/` — Captures demo run outputs for review.

### Architecture & Coordination Logic

End-to-end flow (CLI or UI) is orchestrated in `pipeline.py`:

1. **Ingest SOPs** ➜ `IngestorAgent.run()` cleans docs, chunks them, and writes `data/chunks.json`.
2. **Build embeddings** ➜ `VectorStore.build()` loads chunks, encodes them, and persists a FAISS IndexFlatIP file under `data/`.
3. **Process tickets** (loop):
   - `TriageAgent.assess()` classifies category/priority/route via keyword rules.
   - If routed to automation, `ResponderAgent.respond()` retrieves top SOP chunks, constructs the system prompt, and calls `call_local_model()` (llama-cpp + fallback). Responses cite the retrieved context.
   - `AuditorAgent.review()` enforces PII/unsafe/tone constraints. Drafts that pass become `auto_send`; failures escalate to human review.
4. Final ticket objects (original ticket + agent outputs) are appended to `results/run_results.json` and surfaced in the UI.

The Streamlit UI simply wraps this orchestration, so both entry points exercise exactly the same coordination logic.

### Agent Responsibilities & Task Decomposition

| Agent | Inputs | Responsibilities | Outputs |
| --- | --- | --- | --- |
| **Ingestor** | SOP `.txt` files | Remove obvious PII, split into ~420-char chunks, version metadata | `chunks.json`, `metadata.json` |
| **Triage** | Raw ticket | Keyword classification, rule-based priority, routing (auto vs human) | `category`, `priority`, `route` |
| **Responder (RAG + LLM)** | Ticket + cleaned body + FAISS vectors | Retrieve top-k contexts, assemble prompt, call local llama, deterministic fallback, trim to ≤6 sentences | Draft, citations, confidence, source |
| **Auditor** | Draft | Regex PII scan, unsafe lexicon, sentence-count guard | `pass/fail`, issue list |
| **Policy/UI Layer** | Full run context | Display execution stages, allow rerun, highlight escalations | Interactive dashboard |

This decomposition keeps each responsibility single-purpose, making it easy to swap implementations (e.g., replace Triage rules with a classifier or plug in a new auditor).

### Real-World Scenario Alignment

- **Billing vs. technical routing:** Reflects common BPO workflows where low/medium billing issues can be auto-resolved, while outages or account changes escalate.
- **SOP-grounded responses:** Ensures every draft references internal procedures—critical for compliance-heavy environments.
- **Safety gate:** Mimics a trust-and-safety review that blocks PII leakage or policy-violating language before a response is sent.
- **Results archive:** `results/run_results.json` acts as an audit log you could ship to CRM or analytics tooling.

### UI Walkthrough

The Streamlit UI (`ui_app.py`) exposes the system to non-technical reviewers:

- **Run Controls:** Button to (re)build vectors, run the multi-agent pipeline, and optionally choose which GGUF model path to use for the session (falls back if unset).
- **Environment Panel:** Update `LOCAL_LLM_MODEL_PATH` live in the sidebar; the backend reuses the cached llama-cpp handle so you only pay the load cost once per process.
- **Ticket Explorer:** For each ticket, shows triage attributes, responder draft with inline citations, LLM source (local vs simulated), auditor verdict, and final route decision.
- **Agent Timeline:** Visual chips describe which agent handled the ticket and whether it passed/fail—useful for judging coordination logic.
- **Logs Panel:** Surfaces llama-cpp load messages or fallback explanations so evaluators understand when/why behavior changes.

Because the UI simply calls into `run_pipeline()` it is always consistent with CLI behavior, ensuring the project demonstrates true end-to-end automation rather than separate demos.

