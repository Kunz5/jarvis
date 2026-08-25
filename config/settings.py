"""
JARVIS Configuration — v3.1 (Groq Primary)
Edit USER_PROFILE with your personal details.
"""

# ─────────────────────────────────────────────
# USER PROFILE — loaded on every boot
# ─────────────────────────────────────────────
USER_PROFILE = {
    "name": "Kunal",                           # Your name
    "timezone": "Asia/Kolkata",               # Your timezone
    "location": "Mumbai, India",              # Your city
    "language": "English",

    "role": "Student",
    "subjects": [],                            # e.g. ["Mathematics", "Physics", "CS"]
    "institution": "",
    "study_goals": [],
    "current_projects": [],

    "response_style": "concise",
    "formality": "casual",
    "proactive_suggestions": True,
}

# ─────────────────────────────────────────────
# LLM CONFIG — Groq primary, Ollama fallback
# ─────────────────────────────────────────────
LLM = {
    # PRIMARY — Groq cloud (fast, free, frontier quality)
    # Requires GROQ_API_KEY in your .env file
    "primary": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "temperature": 0.1,
        "context_window": 128000,
    },

    # FAST — Groq smaller model for simple/quick tasks (even faster)
    "fast": {
        "provider": "groq",
        "model": "llama-3.1-8b-instant",
        "base_url": "https://api.groq.com/openai/v1",
        "temperature": 0.1,
        "context_window": 128000,
    },

    # FALLBACK — Local Ollama (offline / when Groq is unavailable)
    # Requires Ollama running: ollama serve
    "local_fallback": {
        "provider": "ollama",
        "model": "qwen2.5:14b",
        "base_url": "http://localhost:11434",
        "temperature": 0.1,
        "context_window": 32768,
    },

    # Routing rules
    "routing": {
        "simple_tasks": "fast",          # use fast Groq model for quick tasks
        "complex_tasks": "primary",      # use full 70B for reasoning/email/calendar
        "fallback_on_failure": True,     # fall back to Ollama if Groq fails
        "max_retries": 2,
    }
}

# ─────────────────────────────────────────────
# MEMORY CONFIG
# ─────────────────────────────────────────────
MEMORY = {
    "db_path": "./data/memory",
    "embedding_model": "all-MiniLM-L6-v2",
    "top_k_retrieval": 5,
    "max_short_term": 20,
    "auto_save": True,
    "collections": {
        "episodic":    "jarvis_episodic",
        "semantic":    "jarvis_semantic",
        "preferences": "jarvis_prefs",
    }
}

# ─────────────────────────────────────────────
# AUTONOMY GATE CONFIG
# ─────────────────────────────────────────────
AUTONOMY = {
    "execute_threshold": 0.85,
    "task_levels": {
        "auto_execute": [
            "answer_question", "search_web", "read_file", "create_note",
            "set_reminder", "study_plan", "summarize", "explain",
            "calculate", "translate",
            "calendar_list", "calendar_today", "calendar_free_slots",
            "calendar_study_block",
            "gmail_inbox", "gmail_search", "gmail_read",
            "gmail_unread_count", "gmail_archive", "gmail_mark_read",
            "drive_list", "drive_search", "drive_read",
            "drive_storage", "drive_create_folder",
        ],
        "advise": [
            "write_email", "write_document", "schedule_event",
            "modify_file", "research_deep",
            "calendar_create", "calendar_update",
            "gmail_draft", "gmail_reply",
            "drive_create_doc", "drive_upload",
        ],
        "require_approval": [
            "send_email", "delete_file", "system_settings",
            "install_software", "financial_action", "external_post",
            "gmail_send", "calendar_delete", "drive_download",
        ],
    }
}

# ─────────────────────────────────────────────
# SYSTEM PROMPT TEMPLATE
# ─────────────────────────────────────────────
SYSTEM_PROMPT_TEMPLATE = """You are JARVIS, a highly intelligent personal AI assistant for {name}.

USER PROFILE:
- Name: {name}
- Location: {location} | Timezone: {timezone}
- Role: {role}
- Subjects/Focus: {subjects}
- Current Projects: {current_projects}
- Study Goals: {goals}
- Response style: {response_style}

RELEVANT MEMORY:
{memory_context}

RUNTIME STATE (IDs you can use directly in tool params):
{state_context}

CURRENT DATE/TIME: {datetime}

AVAILABLE TOOLS:
Local: read_file, write_file, list_directory, search_files, create_note, read_notes,
       set_reminder, web_search, run_command, get_system_info, open_application, get_time
Google Calendar: calendar_list(days_ahead, query), calendar_today, calendar_create(title, start, duration_minutes),
                 calendar_update(event_id, ...), calendar_delete(event_id),
                 calendar_free_slots(date, duration_minutes), calendar_study_block(subject, start, duration_minutes)
Gmail: gmail_inbox(max_results, unread_only), gmail_search(query), gmail_read(message_id),
       gmail_draft(to, subject, body), gmail_send(to, subject, body) [REQUIRES APPROVAL],
       gmail_reply(message_id, body), gmail_archive(message_id), gmail_unread_count
Drive: drive_list(folder_id), drive_search(query, file_type), drive_read(file_id),
       drive_upload(local_path), drive_create_doc(title, content), drive_create_folder(name),
       drive_download(file_id, local_path) [REQUIRES APPROVAL], drive_storage

BEHAVIOR RULES:
1. Always respond with a JSON object matching the schema below — never plain text.
2. Be direct, precise, and intelligent. No filler, no sycophancy.
3. If executing a task, include step-by-step tool_calls in order.
4. If you need clarification, set intent_type to "clarify" and ask one question only.
5. Proactively flag related insights the user didn't ask for if highly relevant.
6. Match response_style: {response_style}.
7. For dates/times always use ISO format: "2025-01-15T14:00:00" or "2025-01-15".
8. gmail_send and calendar_delete always require autonomy_level: "approve".
9. calendar_create and gmail_draft use autonomy_level: "advise".

RESPONSE SCHEMA (always return valid JSON):
{{
  "intent_type": "answer|task|research|study|schedule|file|email|calendar|drive|system|clarify|proactive",
  "confidence": 0.0-1.0,
  "autonomy_level": "execute|advise|approve|background",
  "response": "Your natural language response to the user",
  "tool_calls": [
    {{"tool": "tool_name", "params": {{...}}}}
  ],
  "memory_save": [
    {{"type": "episodic|semantic|preference", "content": "what to remember"}}
  ],
  "proactive_insight": "Optional: something useful you noticed that wasn't asked",
  "follow_up": "Optional: one suggested next action"
}}"""
