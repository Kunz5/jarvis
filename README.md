# JARVIS — Personal AI Operating System
### Phase 1: Brain + CLI + Memory + Autonomy Gate

Zero cost. Fully local. No API keys required to start.

---

## What this is

A fully offline AI assistant that runs on your machine using local LLMs via Ollama.
- **Brain**: Qwen2.5 14B or Qwen3.5 35B-A3B (local, CUDA-accelerated on your Nvidia GPU)
- **Memory**: ChromaDB vector store — JARVIS never forgets, never asks you to repeat yourself
- **Autonomy Gate**: Execute/Advise/Approve — intelligent action routing with no friction
- **Tools**: File system, web search, notes, reminders, system control

---

## Requirements

- Python 3.10+
- 16GB RAM
- Nvidia GPU (CUDA) — for fast local inference
- ~10GB disk space for models

---

## Setup (one time)

```bash
# 1. Clone / navigate to this folder
cd jarvis

# 2. Run setup
python setup.py

# 3. Edit your profile
# Open config/settings.py and fill in USER_PROFILE with your name, subjects, goals
```

---

## Running JARVIS

```bash
# Terminal 1 — start the LLM server
ollama serve

# Terminal 2 — start JARVIS
python main.py
```

---

## Upgrading to best model (recommended)

After setup, download the highest-quality model for your hardware:

```bash
# Best for 16GB RAM + Nvidia GPU (MoE — fast + smart)
ollama pull qwen3.5:35b-a3b

# Then update config/settings.py:
# LLM["primary"]["model"] = "qwen3.5:35b-a3b"
```

---

## CLI Commands

| Command | Action |
|---|---|
| `/help` | Show all commands |
| `/memory` | Show memory stats |
| `/memory <query>` | Search your memories |
| `/clear` | Clear conversation context |
| `/reset` | Reset session, keep long-term memory |
| `/health` | Full system status |
| `/exit` | Quit |

---

## Example interactions

```
[JARVIS] → What's on my study plan for today?
[JARVIS] → Remind me to review calculus at 8pm
[JARVIS] → Search the web for the best spaced repetition techniques
[JARVIS] → Create a note about today's physics lecture
[JARVIS] → Find all PDF files in my Documents folder
[JARVIS] → Write me a 2-week study plan for my finals
```

---

## Architecture

```
Input → Context Builder (memory injection)
      → Claude/LLM API (structured JSON response)
      → Autonomy Gate (execute/advise/approve)
      → Tool Dispatcher (file, web, system)
      → Memory Write-back (ChromaDB)
      → Response
```

---

## Phase Roadmap

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ Built | Brain + CLI + Memory + Autonomy Gate |
| 2 | Next | Google Calendar, Gmail, Drive integration |
| 3 | Planned | Browser control (Playwright) |
| 4 | Planned | Desktop UI (Tauri) |
| 5 | Planned | Automation engine + proactive triggers |
| 6 | Planned | Voice (Whisper) + OS-level control |

---

## Optional: Groq cloud fallback

If local inference is too slow or a model isn't available, JARVIS can fall back to
Groq's free tier (Llama 3.3 70B — 500K tokens/day free).

```bash
# 1. Sign up at groq.com (free, no credit card)
# 2. Get API key
# 3. Add to .env:
GROQ_API_KEY=your_key_here
```

JARVIS will automatically use Groq only when local models fail.

---

## Privacy

Everything runs locally. No data leaves your machine unless you:
- Use the web search tool (searches DuckDuckGo)
- Enable the Groq fallback (sends that specific request to Groq)

Your notes, memory, conversations — all on-disk, unencrypted, yours.
