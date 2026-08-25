"""
JARVIS Tool Registry
Phase 1: File system, web search, notes, reminders, system info.
Tools are registered here and dispatched by the brain.
"""

import asyncio
import json
import os
import subprocess
import platform
from datetime import datetime
from typing import Any, Callable, Optional
import aiofiles


class ToolResult:
    @staticmethod
    def ok(output: Any = None) -> dict:
        return {"success": True, "output": str(output) if output else None}

    @staticmethod
    def err(error: str) -> dict:
        return {"success": False, "error": error, "output": None}


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Callable] = {}
        self._register_all()

    def _register_all(self):
        """Register all Phase 1 tools."""
        self.register("read_file", self._read_file)
        self.register("write_file", self._write_file)
        self.register("list_directory", self._list_directory)
        self.register("search_files", self._search_files)
        self.register("create_note", self._create_note)
        self.register("read_notes", self._read_notes)
        self.register("set_reminder", self._set_reminder)
        self.register("web_search", self._web_search)
        self.register("run_command", self._run_command)
        self.register("get_system_info", self._get_system_info)
        self.register("open_application", self._open_application)
        self.register("get_time", self._get_time)
        self.register("save_to_memory", self._save_to_memory)

    def register(self, name: str, fn: Callable):
        self._tools[name] = fn

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    async def execute(self, tool_name: str, params: dict) -> dict:
        if tool_name not in self._tools:
            return ToolResult.err(f"Unknown tool: {tool_name}")
        try:
            fn = self._tools[tool_name]
            if asyncio.iscoroutinefunction(fn):
                return await fn(**params)
            return fn(**params)
        except TypeError as e:
            return ToolResult.err(f"Tool param error for '{tool_name}': {e}")
        except Exception as e:
            return ToolResult.err(f"Tool '{tool_name}' failed: {e}")

    # ─────────────────────────────────────────────
    # FILE SYSTEM TOOLS
    # ─────────────────────────────────────────────

    async def _read_file(self, path: str) -> dict:
        try:
            path = os.path.expanduser(path)
            async with aiofiles.open(path, "r", encoding="utf-8") as f:
                content = await f.read()
            return ToolResult.ok(content[:8000])  # Cap at 8K chars
        except Exception as e:
            return ToolResult.err(str(e))

    async def _write_file(self, path: str, content: str, mode: str = "w") -> dict:
        try:
            path = os.path.expanduser(path)
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            async with aiofiles.open(path, mode, encoding="utf-8") as f:
                await f.write(content)
            return ToolResult.ok(f"Written to {path}")
        except Exception as e:
            return ToolResult.err(str(e))

    def _list_directory(self, path: str = ".", show_hidden: bool = False) -> dict:
        try:
            path = os.path.expanduser(path)
            entries = os.listdir(path)
            if not show_hidden:
                entries = [e for e in entries if not e.startswith(".")]
            entries.sort()
            dirs = [e + "/" for e in entries if os.path.isdir(os.path.join(path, e))]
            files = [e for e in entries if os.path.isfile(os.path.join(path, e))]
            output = f"Directory: {path}\n"
            output += "\n".join(dirs + files)
            return ToolResult.ok(output)
        except Exception as e:
            return ToolResult.err(str(e))

    def _search_files(self, query: str, path: str = "~", extension: str = "") -> dict:
        try:
            path = os.path.expanduser(path)
            matches = []
            for root, dirs, files in os.walk(path):
                # Skip hidden directories
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for f in files:
                    if query.lower() in f.lower():
                        if not extension or f.endswith(extension):
                            matches.append(os.path.join(root, f))
                    if len(matches) >= 20:
                        break
                if len(matches) >= 20:
                    break

            if not matches:
                return ToolResult.ok(f"No files matching '{query}' found in {path}")
            return ToolResult.ok("\n".join(matches))
        except Exception as e:
            return ToolResult.err(str(e))

    # ─────────────────────────────────────────────
    # NOTES TOOLS
    # ─────────────────────────────────────────────

    async def _create_note(self, title: str, content: str, tags: list = None) -> dict:
        notes_dir = os.path.expanduser("~/jarvis_notes")
        os.makedirs(notes_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c if c.isalnum() or c in " -_" else "_" for c in title)
        filename = f"{timestamp}_{safe_title[:40]}.md"
        path = os.path.join(notes_dir, filename)

        tags_str = ", ".join(tags) if tags else ""
        note_content = f"# {title}\n\n"
        note_content += f"*Created: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n"
        if tags_str:
            note_content += f"*Tags: {tags_str}*\n"
        note_content += f"\n{content}\n"

        async with aiofiles.open(path, "w", encoding="utf-8") as f:
            await f.write(note_content)

        return ToolResult.ok(f"Note saved: {path}")

    async def _read_notes(self, query: str = "", limit: int = 5) -> dict:
        notes_dir = os.path.expanduser("~/jarvis_notes")
        if not os.path.exists(notes_dir):
            return ToolResult.ok("No notes found.")

        notes = sorted(
            [f for f in os.listdir(notes_dir) if f.endswith(".md")],
            reverse=True,
        )[:limit]

        results = []
        for note_file in notes:
            if query and query.lower() not in note_file.lower():
                continue
            path = os.path.join(notes_dir, note_file)
            async with aiofiles.open(path, "r", encoding="utf-8") as f:
                content = await f.read()
            results.append(f"--- {note_file} ---\n{content[:500]}")

        if not results:
            return ToolResult.ok("No matching notes found.")
        return ToolResult.ok("\n\n".join(results))

    # ─────────────────────────────────────────────
    # REMINDER TOOL (Phase 1: saves to file)
    # ─────────────────────────────────────────────

    async def _set_reminder(self, text: str, when: str) -> dict:
        reminders_path = os.path.expanduser("~/jarvis_notes/reminders.json")
        reminders = []

        if os.path.exists(reminders_path):
            async with aiofiles.open(reminders_path, "r") as f:
                try:
                    reminders = json.loads(await f.read())
                except Exception:
                    reminders = []

        reminders.append({
            "text": text,
            "when": when,
            "created": datetime.now().isoformat(),
            "done": False,
        })

        async with aiofiles.open(reminders_path, "w") as f:
            await f.write(json.dumps(reminders, indent=2))

        return ToolResult.ok(f"Reminder set: '{text}' for {when}")

    # ─────────────────────────────────────────────
    # WEB SEARCH (DuckDuckGo — no API key needed)
    # ─────────────────────────────────────────────

    async def _web_search(self, query: str, max_results: int = 5) -> dict:
        try:
            import httpx
            url = "https://html.duckduckgo.com/html/"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            }
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                r = await client.post(url, data={"q": query}, headers=headers)
                r.raise_for_status()

            # Parse results from HTML
            from html.parser import HTMLParser

            class DDGParser(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.results = []
                    self._current = {}
                    self._in_result = False
                    self._in_title = False
                    self._in_snippet = False

                def handle_starttag(self, tag, attrs):
                    attrs = dict(attrs)
                    if tag == "div" and "result__body" in attrs.get("class", ""):
                        self._in_result = True
                        self._current = {}
                    if self._in_result and tag == "a" and "result__a" in attrs.get("class", ""):
                        self._in_title = True
                        self._current["url"] = attrs.get("href", "")
                    if self._in_result and tag == "a" and "result__snippet" in attrs.get("class", ""):
                        self._in_snippet = True

                def handle_data(self, data):
                    if self._in_title:
                        self._current["title"] = data.strip()
                    if self._in_snippet:
                        self._current.setdefault("snippet", "")
                        self._current["snippet"] += data

                def handle_endtag(self, tag):
                    if self._in_title and tag == "a":
                        self._in_title = False
                    if self._in_snippet and tag == "a":
                        self._in_snippet = False
                    if self._in_result and tag == "div":
                        if self._current.get("title"):
                            self.results.append(self._current)
                            self._current = {}
                        self._in_result = False

            parser = DDGParser()
            parser.feed(r.text)

            results = parser.results[:max_results]
            if not results:
                return ToolResult.ok(f"No results found for: {query}")

            output_lines = [f"Search results for: {query}\n"]
            for i, res in enumerate(results, 1):
                output_lines.append(f"{i}. {res.get('title', 'No title')}")
                output_lines.append(f"   {res.get('snippet', '').strip()}")
                output_lines.append(f"   URL: {res.get('url', '')}\n")

            return ToolResult.ok("\n".join(output_lines))

        except Exception as e:
            return ToolResult.err(f"Web search failed: {e}")

    # ─────────────────────────────────────────────
    # SYSTEM TOOLS
    # ─────────────────────────────────────────────

    def _run_command(self, command: str, shell: bool = True) -> dict:
        """Run a shell command. Gated by autonomy gate in prod."""
        try:
            result = subprocess.run(
                command,
                shell=shell,
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = result.stdout.strip() or result.stderr.strip()
            return ToolResult.ok(output or "(no output)")
        except subprocess.TimeoutExpired:
            return ToolResult.err("Command timed out after 30s")
        except Exception as e:
            return ToolResult.err(str(e))

    def _get_system_info(self) -> dict:
        try:
            info = {
                "os": platform.system(),
                "version": platform.version(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "cwd": os.getcwd(),
                "home": os.path.expanduser("~"),
            }
            return ToolResult.ok(json.dumps(info, indent=2))
        except Exception as e:
            return ToolResult.err(str(e))

    def _open_application(self, app_name: str) -> dict:
        system = platform.system()
        try:
            if system == "Windows":
                subprocess.Popen(["start", app_name], shell=True)
            elif system == "Darwin":
                subprocess.Popen(["open", "-a", app_name])
            else:  # Linux
                subprocess.Popen([app_name])
            return ToolResult.ok(f"Opening {app_name}...")
        except Exception as e:
            return ToolResult.err(str(e))

    def _get_time(self) -> dict:
        now = datetime.now()
        return ToolResult.ok(
            f"Current time: {now.strftime('%H:%M:%S')}\n"
            f"Date: {now.strftime('%A, %d %B %Y')}"
        )

    async def _save_to_memory(self, content: str, memory_type: str = "semantic") -> dict:
        """Explicit memory save — used when brain wants to remember something specific."""
        return ToolResult.ok(f"Memory queued for save: {content[:100]}...")
