# JARVIS

**A local-first AI agent that runs on my own GPU and is allowed to touch my real Google account — carefully.**

JARVIS is a personal assistant built around a local large language model. It remembers
across sessions, parses natural language into concrete calendar and email actions, and
executes them against live Google Workspace APIs. The interesting part is not that it
calls an LLM — it is everything built *around* the LLM to make that safe and reliable.

```
> block 4 to 6 tomorrow for physics
  → calendar_create   {start: 2026-08-26T16:00+05:30, end: 18:00, title: "Physics"}
  ⚠ ADVISE — draft shown, awaiting confirmation

> what's on my plate today
  → calendar_today    ✓ executed
```

---

## Why I built it

I wanted an assistant that worked without sending my email, calendar and notes to a
third-party API, and that I could actually trust with write access to my own accounts.
Cloud assistants fail the first requirement. Most local LLM wrappers fail the second —
they let the model decide what is safe to do, which is exactly the wrong place to put
that decision.

---

## Architecture

```mermaid
flowchart TD
    A[User input] --> B[Input Polisher]
    B --> C{Intent Router<br/>deterministic, no LLM}
    C -->|confidence >= 0.80| D[Params extracted directly]
    C -->|ambiguous| E[LLM Structuring Layer]
    E --> F[Robust JSON Parser]
    D --> G
    F --> G{Autonomy Gate<br/>classifies by TOOL NAME}
    G -->|read-only| H[EXECUTE immediately]
    G -->|creates/edits| I[ADVISE - show draft first]
    G -->|send/delete/shell| J[APPROVE - hard stop]
    H --> K[Tool Registry ~40 tools]
    I --> K
    J --> K
    K --> L[Google Calendar / Gmail / Drive]
    K --> M[Filesystem / notes / web search]
    L --> N[ChromaDB memory write-back]
    M --> N
    N --> O[Response]

    P[(Ollama<br/>Qwen2.5 local)] -.-> E
```

---

## Three decisions worth examining

### 1. The autonomy gate classifies by tool, not by intent

The obvious way to decide whether an action needs confirmation is to ask the LLM how
risky it thinks the request is. That is unreliable — the model mislabels intent, and a
mislabel means an email gets sent that shouldn't have been.

Instead, the gate ignores the model's opinion entirely and switches on the **name of the
tool about to be called**. That mapping is a hard-coded set, not config:

| Level | Behaviour | Tools |
|---|---|---|
| `EXECUTE` | Runs immediately | read-only: `calendar_list`, `gmail_inbox`, `drive_search`, `read_file`, `web_search` … |
| `ADVISE` | Shows a draft, waits | `calendar_create`, `calendar_update`, `gmail_draft`, `write_file` … |
| `APPROVE` | Hard stop, explicit confirm | `gmail_send`, `calendar_delete`, `run_command`, `delete_file` |
| `BACKGROUND` | Silent, notifies on completion | long-running jobs |

The decision is deterministic and auditable. A prompt-injection attack that convinces
the model it is in "trusted mode" still cannot get `gmail_send` past the gate, because
the gate never reads the model's reasoning.

### 2. LLM JSON output is treated as hostile

`core/json_parser.py` assumes the model will return malformed output, because it does.
It handles plain prose where JSON was requested, truncated objects, markdown code
fences, double-encoded JSON, and JSON embedded in surrounding chatter — trying each
strategy in turn and falling back to a guaranteed-valid structure. It never raises and
never silently drops fields. In practice this is the difference between an agent that
works and one that crashes every twentieth turn.

### 3. Deterministic routing before the LLM, not after

`core/intent_router.py` classifies domain and action with pattern matching first. If it
clears a 0.80 confidence threshold, the request never reaches the model at all — the
tool call is constructed directly. The LLM is only invoked to fill in parameters it
cannot extract. Same for time: `core/time_parser.py` resolves *"next Monday 10am"*,
*"in 2 hours"*, *"shift by 30 mins"* and *"block 4 to 8"* to timezone-aware ISO 8601
timestamps with no model call.

This makes the common path fast and repeatable, and it means a wrong answer is a bug I
can find rather than a sampling artefact I can only hope goes away.

---

## What it can do

**Calendar** — list, today's agenda, create, update, delete, find free slots, create study blocks
**Gmail** — inbox, search, read, draft, send, reply, archive, mark read, unread count
**Drive** — list, search, read, create folder, create doc, upload
**Local** — read/write files, search filesystem, notes, reminders, system info, run commands
**Web** — DuckDuckGo search

Memory is a ChromaDB vector store, so context persists across sessions and restarts.

---

## Stack

`Python 3.10+` · `Ollama` (Qwen2.5 14B, CUDA) · `ChromaDB` + `sentence-transformers`
`google-api-python-client` + OAuth 2.0 · `rich` / `prompt_toolkit` · `pydantic` · `pytz`
Optional Groq fallback when local inference is unavailable.

---

## Running it

```bash
pip install -r requirements.txt
python setup.py                 # creates directories, checks Ollama, pulls model

ollama serve                    # terminal 1
python main.py                  # terminal 2
```

Google integration is optional. To enable it, create OAuth credentials in Google Cloud
Console (Desktop app), download the client secret to `data/google_credentials.json`, and
run any calendar command — the browser consent flow runs once and caches a token.

**`data/` is gitignored in full.** Credentials and tokens never enter version control.

---

## Limitations — read this before being impressed

- **Single user, single machine.** No multi-user support, no auth beyond the OS.
- **Requires a decent GPU.** On CPU-only inference the latency makes it unpleasant.
- **The router is pattern-based**, so phrasings outside its signal tables fall through
  to the LLM path and are slower and less predictable.
- **No test suite.** This is the largest gap and the next thing I would fix.
- **Memory retrieval is naive** — nearest-neighbour over embeddings with no reranking or
  recency weighting, so it occasionally surfaces stale context.
- **Google Tasks is not integrated** — only Calendar, Gmail and Drive.
- Tool errors surface as messages rather than being retried or repaired.

---

## Roadmap

| Phase | Status |
|---|---|
| 1 — Brain, CLI, memory, autonomy gate | Built |
| 2 — Google Calendar / Gmail / Drive | Built |
| 3 — Browser control (Playwright) | Planned |
| 4 — Desktop UI (Tauri) | Planned |
| 5 — Proactive automation triggers | Planned |
| 6 — Voice via Whisper | Planned |

---

## A note on this repository's history

JARVIS was developed locally before it was published here. The commit history was
reconstructed from four real development snapshots (`phase1` → `phase2 v3.1`) so the
evolution of the architecture is visible rather than collapsed into a single commit.
The commits are genuine versions; their dates are the date of publication, not of
original authorship.
