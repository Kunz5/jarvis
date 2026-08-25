"""
JARVIS Configuration
Edit this file to set your profile, preferences, and system settings.
"""

# ─────────────────────────────────────────────
# USER PROFILE — JARVIS loads this on every boot
# ─────────────────────────────────────────────
USER_PROFILE = {
    "name": "User",                          # Your name
    "timezone": "Asia/Kolkata",              # Your timezone
    "location": "Mumbai, India",             # Your city
    "language": "English",

    # Academic context
    "role": "Student",
    "subjects": [],                          # e.g. ["Mathematics", "Physics", "CS"]
    "institution": "",                       # Your school/university
    "study_goals": [],                       # e.g. ["Ace finals", "Learn ML"]
    "current_projects": [],                  # Active projects JARVIS should know about

    # Preferences
    "response_style": "concise",            # "concise" | "detailed"
    "formality": "casual",                  # "casual" | "professional"
    "proactive_suggestions": True,          # JARVIS suggests improvements unprompted
}

# ─────────────────────────────────────────────
# LLM CONFIG — Local models via Ollama
# ─────────────────────────────────────────────
LLM = {
    # Primary brain - best quality for your 16GB RAM + Nvidia GPU
    "primary": {
        "provider": "ollama",
        "model": "llama3.1:8b",             # Change to qwen3.5:35b-a3b after download
        "base_url": "http://localhost:11434",
        "temperature": 0.1,                 # Low = more deterministic, better for tasks
        "context_window": 32768,
    },

    # Fast model - for simple tasks, rapid responses
    "fast": {
        "provider": "ollama",
        "model": "llama3.1:8b",
        "base_url": "http://localhost:11434",
        "temperature": 0.1,
        "context_window": 8192,
    },

    # Cloud fallback - Groq free tier (optional, requires GROQ_API_KEY in .env)
    "cloud_fallback": {
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "temperature": 0.1,
        "context_window": 128000,
    },

    # Routing rules
    "routing": {
        "simple_tasks": "fast",             # reminders, file ops, quick lookups
        "complex_tasks": "primary",         # research, planning, reasoning
        "fallback_on_failure": False,        # auto-fallback to cloud if local fails
        "max_retries": 2,
    }
}

# ─────────────────────────────────────────────
# MEMORY CONFIG
# ─────────────────────────────────────────────
MEMORY = {
    "db_path": "./data/memory",             # ChromaDB storage path
    "embedding_model": "all-MiniLM-L6-v2", # Local embedding model (fast, free)
    "top_k_retrieval": 5,                   # How many memory chunks to inject per request
    "max_short_term": 20,                   # Messages to keep in active context
    "auto_save": True,                      # Auto-save important info from conversations
    "collections": {
        "episodic": "jarvis_episodic",      # Events, tasks, conversations
        "semantic": "jarvis_semantic",      # Facts, knowledge, notes
        "preferences": "jarvis_prefs",     # User preferences learned over time
    }
}

# ─────────────────────────────────────────────
# AUTONOMY GATE CONFIG
# ─────────────────────────────────────────────
AUTONOMY = {
    # Confidence threshold to auto-execute (0.0 - 1.0)
    "execute_threshold": 0.85,

    # Task categories and their default autonomy level
    "task_levels": {
        # Always execute immediately
        "auto_execute": [
            "answer_question",
            "search_web",
            "read_file",
            "create_note",
            "set_reminder",
            "study_plan",
            "summarize",
            "explain",
            "calculate",
            "translate",
            "calendar_list",
            "calendar_today",
            "calendar_free_slots",
            "calendar_study_block",
            "gmail_inbox",
            "gmail_search",
            "gmail_read",
            "gmail_unread_count",
            "gmail_archive",
            "gmail_mark_read",
            "drive_list",
            "drive_search",
            "drive_read",
            "drive_storage",
            "drive_create_folder",
            "calendar_create",
            "calendar_update",
        ],
        # Show draft, wait for signal
        "advise": [
            "write_email",
            "write_document",
            "schedule_event",
            "modify_file",
            "research_deep",
            "gmail_draft",
            "gmail_reply",
            "drive_create_doc",
            "drive_upload",
        ],
        # Hard stop — require explicit approval
        "require_approval": [
            "send_email",
            "delete_file",
            "system_settings",
            "install_software",
            "financial_action",
            "external_post",
            "gmail_send",
            "calendar_delete",
            "drive_download",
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

CURRENT DATE/TIME: {datetime}

AVAILABLE TOOLS:
Local: read_file, write_file, list_directory, search_files, create_note, read_notes,
       set_reminder, web_search, run_command, get_system_info, open_application, get_time
Calendar tools: Calendar Tools (USE EXACT NAMES ONLY):
- calendar_create(title, start, duration_minutes)
- calendar_update(event_id, ...)
- calendar_list(days_ahead, query)
- calendar_today
- calendar_delete(event_id)
- calendar_free_slots(date, duration_minutes)
- calendar_study_block(subject, start, duration_minutes)

IMPORTANT:
- NEVER say "Google Calendar"
- ALWAYS use exact tool names like calendar_create or calendar_update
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
CRITICAL:
You MUST ALWAYS return a valid JSON response.
DO NOT respond in plain text.
If you fail to follow JSON format, the system will break.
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
