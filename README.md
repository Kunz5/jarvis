# JARVIS

**A free AI agent that runs entirely on my own machine — and is trusted with
write access to my real Google account.**

[![tests](https://github.com/Kunz5/jarvis/actions/workflows/tests.yml/badge.svg)](https://github.com/Kunz5/jarvis/actions/workflows/tests.yml)

```
> block 4 to 8 tomorrow for physics
  → calendar_create   26 Aug 16:00 – 20:00 · "Physics"
  ⚠ ADVISE — draft shown, awaiting confirmation

> what's on my plate today
  → calendar_today    ✓ executed

> email sir saying i won't make it to practice
  → gmail_draft       ⚠ APPROVE — nothing sends without an explicit yes
```

No API bill. No subscription. Nothing leaves the machine unless I ask it to.

---

## Two versions live in this repository

| Branch | What it is |
|---|---|
| **[`main`](https://github.com/Kunz5/jarvis/tree/main)** — you are here | **JARVIS v1.** A command-line agent driven by a local Ollama model, with the deterministic intent router, the tool-name autonomy gate and the hostile-output JSON parser described on this page. 5,500 lines of Python, 69 tests. Everything written below documents v1. |
| **[`v2`](https://github.com/Kunz5/jarvis/tree/v2)** | **JARVIS 2.** The successor: a Windows desktop application instead of a CLI — command palette, push-to-talk voice, a durable task engine with approvals, automations, a phone bridge, and an MCP server so external agents can call its tools. Inference moved off the local GPU to hosted providers, so it runs on a laptop with no GPU at all. |

v1 is not deleted and not superseded in place. It still runs, and it is the
version this page describes. v2 is a rewrite rather than a patch: different
process model, different interface, different inference path. Keeping both
branches means the two designs can be read against each other.

### What v2 changed

The `v2` branch opens with a baseline commit — the application as it actually
ran before the reliability work — so its own history shows what each change did
rather than presenting the finished thing as if it arrived whole.

| Change | Where it landed |
|---|---|
| **Provider reliability.** Smaller requests, capacity-aware routing across providers, and wait-and-resume instead of failing a task when a provider is saturated. A usage ledger tracks headroom per provider; tool selection was split out so a request only carries the tools it might need. | `gateway.py`, `agent.py`, `ledger.py`, `toolpick.py` — +767 / −114 across 9 files, with a 194-line capacity test |
| **Retired-model detection.** A provider returning HTTP 410, or "unavailable for free", is read as *this model is gone* rather than as a transient error, and the model is replaced instead of retried forever. | `gateway.py`, `tests/add_keys.py` |
| **Default rotation.** Groq, Gemini, NVIDIA and OpenRouter in order, so no single free tier is a single point of failure. | `config.py` |
| **Reminder card.** An always-on-top card for a firing reminder, with snooze, actions that run at a set time, and an optional camera snapshot. | `tools/misc.py`, `triggers.py`, `db.py` |
| **Phone access.** A private Telegram bot as a phone bridge — ask from the phone, get files sent to it — plus PDF combining and a send-to-phone file tool. | `telegram.py` (231 lines), `tools/files.py`, `server.py`, with `tests/test_phone.py` |
| **Unattended consequential actions.** An opt-in setting that lets JARVIS's own AI run consequential actions without stopping to ask. Outside agents over MCP are unaffected and still cannot; destructive actions still always ask. | `permissions.py` |

Two things worth being straight about in that last row. The permission gate is
still deterministic and still keyed on the action's tier, and the option only
applies to JARVIS's own AI — an outside agent reaching in over MCP cannot be
configured into unattended consequential actions at all. But it does mean the
gate is now configurable where it previously was not, and `permissions.py` has
no test of its own on either branch. That is the next thing to write.

---

## The problem

I was losing a genuinely stupid amount of time to Google Calendar. Not to
planning — to *data entry*. Open the tab, find the day, drag out a block, click
into the title, set the times, save, repeat. Ten seconds of thinking wrapped in
two minutes of clicking, several times a day.

The thinking part is not automatable. The clicking part obviously is. I wanted
to type the thing I already knew I wanted — *"block 4 to 8 tomorrow for
physics"* — and have it exist.

Every product that does this well is a paid cloud service that wants my calendar
and my inbox on its servers. That is a poor trade for a convenience feature, so
I built the local version instead.

## What it is

A command-line agent driven by a local LLM running on my own GPU through Ollama.
It holds persistent memory in a vector store, resolves natural language into
concrete tool calls, and executes them against live Google Calendar, Gmail and
Drive APIs.

**5,500 lines of Python across four development phases.** The interesting part
is not that it calls a language model. It is everything built *around* the model
to make that fast, repeatable, and safe enough to hand real credentials to.

---

## Architecture

```mermaid
flowchart TD
    A[User input] --> B[Input polisher]
    B --> C{Intent router<br/>deterministic · no model call}
    C -->|confidence >= 0.80| D[Tool call built directly]
    C -->|ambiguous| E[LLM structuring layer]
    E --> F[Robust JSON parser]
    D --> G
    F --> G{Autonomy gate<br/>classifies by TOOL NAME}
    G -->|read-only| H[EXECUTE immediately]
    G -->|creates or edits| I[ADVISE · show draft first]
    G -->|send · delete · shell| J[APPROVE · hard stop]
    H --> K[Tool registry · ~40 tools]
    I --> K
    J --> K
    K --> L[Google Calendar · Gmail · Drive]
    K --> M[Filesystem · notes · web search]
    L --> N[ChromaDB memory write-back]
    M --> N
    N --> O[Response]

    P[(Ollama · Qwen2.5<br/>local GPU)] -.-> E
```

---

## Three decisions worth examining

### 1. The autonomy gate classifies by tool, not by intent

The obvious way to decide whether an action needs confirmation is to ask the
model how risky it thinks the request is. That is unreliable — models mislabel
intent, and a mislabel here means an email gets sent that shouldn't have been.

So the gate ignores the model's opinion entirely and switches on the **name of
the tool about to be called**:

| Level | Behaviour | Tools |
|---|---|---|
| `EXECUTE` | Runs immediately | read-only: `calendar_list`, `gmail_inbox`, `drive_search`, `read_file`, `web_search` … |
| `ADVISE` | Shows a draft, waits | `calendar_create`, `calendar_update`, `gmail_draft`, `write_file` … |
| `APPROVE` | Hard stop, explicit confirm | `gmail_send`, `calendar_delete`, `run_command`, `delete_file` |
| `BACKGROUND` | Silent, notifies on completion | long-running jobs |

The decision is deterministic and auditable. A prompt injection that convinces
the model it is in "trusted mode" still cannot get `gmail_send` past the gate,
because the gate never reads the model's reasoning. There is a test asserting
exactly that: a payload claiming `"autonomy_level": "execute"` and
`"confidence": 0.99` on `gmail_send` is still stopped.

### 2. Deterministic routing happens *before* the model, not after

`core/intent_router.py` classifies domain and action by pattern first. If it
clears a 0.80 confidence threshold, the request never reaches the model at all —
the tool call is constructed directly. The model is only invoked to fill in
parameters that couldn't be extracted.

Time resolution works the same way: `core/time_parser.py` turns *"next Monday
10am"*, *"in 2 hours"*, *"1 hour earlier"* and *"block 4 to 8"* into
timezone-aware ISO 8601 timestamps with no model call at all.

This is why it feels fast on consumer hardware. The common path costs zero
inference. It also means a wrong answer is a **bug I can find and fix**, rather
than a sampling artefact I can only hope goes away.

### 3. Model output is treated as hostile

`core/json_parser.py` assumes the model will return malformed output, because it
does. It handles prose where JSON was requested, truncated objects, markdown
fences, double-encoded JSON, and JSON buried in surrounding chatter — trying
each strategy in turn and falling back to a guaranteed-valid structure. It never
raises and never silently drops fields.

In practice this is the difference between an agent that works and one that
dies every twentieth turn.

---

## Testing — and the seven bugs it found

The deterministic core is pure logic, so it is fully testable with no model, no
credentials and no network:

```bash
pip install pytest pytz
python -m pytest tests/ -q
```

```
69 passed
```

Writing that suite found **seven real bugs**, all of which are now regression
tests:

| | Bug | Effect |
|---|---|---|
| 1 | `float(confidence)` on a non-numeric value | The one function documented as *never raising* raised `ValueError` whenever the model returned `"confidence": "high"` — which local models do constantly |
| 2 | `_normalize` wrote `params` back into the caller's dict | Mutated its input while its docstring promised not to |
| 3 | `parse("monday")` | `ValueError: hour must be in 0..23` — a bare day reference crashed the parser |
| 4 | `parse("next week")` | Same crash |
| 5 | `parse("midnight")` → `20:00` | `"night"` is a substring of `"midnight"` and was matched first |
| 6 | `parse("friday afternoon")` → `12:00` | `"noon"` is a substring of `"afternoon"` |
| 7 | `parse_range("block 4 to 8")` → 16:00 → 08:00 **next day** | A sixteen-hour study block. The end time had no am/pm, resolved to 08:00, had already passed, and rolled to tomorrow |

Bug 7 is in the exact feature the project exists for. It had been sitting there
since v2 v2 and I had never noticed, because I had never typed a range whose end
hour was greater than six.

Two structural fixes came out of the same pass:

- **`core/__init__.py` now resolves exports lazily (PEP 562).** It previously
  imported every submodule eagerly, so importing `core.json_parser` — a
  stdlib-only module — pulled in `core.llm` and therefore `httpx`. That made the
  pure parts of the system impossible to test without the full dependency set
  installed, and made CLI start-up pay for modules a session might never touch.
- **Time-of-day anchors are matched longest-first on word boundaries**, which is
  the class fix for bugs 5 and 6 rather than a patch for two symptoms.

---

## What it can do

**Calendar** — list, today's agenda, create, update, delete, find free slots, create study blocks
**Gmail** — inbox, search, read, draft, send, reply, archive, mark read, unread count
**Drive** — list, search, read, create folder, create doc, upload
**Local** — read/write files, search filesystem, notes, reminders, system info, shell
**Web** — DuckDuckGo search

Memory is a ChromaDB vector store, so context survives restarts.

## Stack

`Python 3.10+` · `Ollama` (Qwen2.5 14B, CUDA) · `ChromaDB` + `sentence-transformers`
`google-api-python-client` + OAuth 2.0 · `rich` / `prompt_toolkit` · `pydantic` · `pytz`
Optional Groq fallback when local inference is unavailable.

## Running it

```bash
pip install -r requirements.txt
python setup.py            # creates directories, checks Ollama, pulls the model

ollama serve               # terminal 1
python main.py             # terminal 2
```

Google integration is optional. Create OAuth credentials in Google Cloud Console
(Desktop app type), save the client secret to `data/google_credentials.json`, and
run any calendar command — the consent flow runs once and caches a token.

> **`data/` is gitignored in full.** Credentials and tokens never enter version
> control. This was checked against the published tree, not just locally.

---

## Limitations — read this before being impressed

- **Single user, single machine.** No multi-user support, no auth beyond the OS.
- **Wants a real GPU.** CPU-only inference works but the latency makes it
  unpleasant to use.
- **The router is pattern-based**, so phrasings outside its signal tables fall
  through to the model path and are slower and less predictable.
- **Only the deterministic core is tested.** The brain, memory store and Google
  tool wrappers have no coverage yet — they need mocking or a live account.
- **Memory retrieval is naive**: nearest-neighbour over embeddings with no
  reranking or recency weighting, so it occasionally surfaces stale context.
- **Google Tasks is not integrated** — Calendar, Gmail and Drive only. Its
  [predecessor](https://github.com/Kunz5/calendar-assistant) *did* write to the
  Tasks API; that capability was lost in the rewrite and has not been rebuilt.
- Tool errors surface as messages rather than being retried or repaired.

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

JARVIS was developed locally before it was published here. The commit history
was reconstructed from four real development snapshots (`phase 1` → `phase 2
v3.1`) so the evolution of the architecture is visible rather than collapsed
into a single commit. The commits are genuine versions; their dates are the date
of publication, not of original authorship.

---

## Timeline

Developed in **April 2026**, across four phases, from a
[300-line calendar CLI](https://github.com/Kunz5/calendar-assistant) written the
previous October.

Published **August 2026**. The lazy package exports, the test suite, and the
seven bug fixes described above were done at publication; the four phase commits
are the original development snapshots.

---

*Kunaal Nirmal Khanwani · April 2026, published August 2026 · MIT licensed.*
