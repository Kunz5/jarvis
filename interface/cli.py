"""
JARVIS CLI Interface — v3.1
Clean terminal UI. No debug spam. Human-quality output.
"""

import asyncio
import sys
import os
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.styles import Style

from core.brain import Brain, BrainResponse
from core.autonomy import AutonomyLevel


JARVIS_BANNER = """
     ██╗ █████╗ ██████╗ ██╗   ██╗██╗███████╗
     ██║██╔══██╗██╔══██╗██║   ██║██║██╔════╝
     ██║███████║██████╔╝██║   ██║██║███████╗
██   ██║██╔══██║██╔══██╗╚██╗ ██╔╝██║╚════██║
╚█████╔╝██║  ██║██║  ██║ ╚████╔╝ ██║███████║
 ╚════╝ ╚═╝  ╚═╝╚═╝  ╚═╝  ╚═══╝  ╚═╝╚══════╝
"""

PROMPT_STYLE = Style.from_dict({"prompt": "bold #5DCAA5"})


class CLI:
    def __init__(self):
        self.console = Console(stderr=False)
        self.brain = Brain()
        self._history_path = os.path.expanduser("~/.jarvis_history")
        self._session = PromptSession(
            history=FileHistory(self._history_path),
            auto_suggest=AutoSuggestFromHistory(),
            style=PROMPT_STYLE,
        )
        self._commands = {
            "/help":   self._cmd_help,
            "/memory": self._cmd_memory,
            "/clear":  self._cmd_clear,
            "/health": self._cmd_health,
            "/reset":  self._cmd_reset,
            "/google": self._cmd_google,
            "/exit":   self._cmd_exit,
            "/quit":   self._cmd_exit,
        }

    async def run(self):
        await self._boot()
        while True:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._session.prompt("\n[JARVIS] → ", style=PROMPT_STYLE),
                )
                user_input = user_input.strip()
                if not user_input:
                    continue

                if user_input.startswith("/"):
                    cmd = user_input.split()[0].lower()
                    if cmd in self._commands:
                        await self._commands[cmd](user_input)
                    else:
                        self.console.print(f"[dim]Unknown command: {cmd}. Type /help[/dim]")
                    continue

                await self._process_input(user_input)

            except EOFError:
                break
            except KeyboardInterrupt:
                self.console.print("\n[dim]Interrupted. Type /exit to quit.[/dim]")
                continue

    async def _boot(self):
        self.console.print(f"[bold #1D9E75]{JARVIS_BANNER}[/bold #1D9E75]")
        self.console.print("[bold]Personal AI Operating System[/bold] — Phase 2\n", justify="center")

        with self.console.status("[bold green]Initializing systems...", spinner="dots"):
            await self.brain.initialize()
            health = await self.brain.health_check()

        self._print_boot_status(health)

    def _print_boot_status(self, health: dict):
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("System", style="dim")
        table.add_column("Status")

        llm = health.get("llm", {})
        if llm.get("groq_primary") or llm.get("groq_fast"):
            table.add_row("Brain (Groq 70B)", "[green]● Online — fast mode active[/green]")
        elif llm.get("groq_key_set"):
            table.add_row("Brain (Groq)", "[yellow]● Key set but model unreachable — check internet[/yellow]")
        else:
            table.add_row("Brain (Groq)", "[red]● GROQ_API_KEY not set — see setup guide[/red]")

        if llm.get("ollama_fallback"):
            table.add_row("Brain (Ollama fallback)", "[green]● Online[/green]")
        else:
            table.add_row("Brain (Ollama fallback)", "[dim]○ Not running (optional — for offline use)[/dim]")

        mem = health.get("memory", {})
        total_memories = sum(mem.get("collections", {}).values())
        table.add_row("Memory", f"[green]● {total_memories} memories loaded[/green]")
        table.add_row("Tools", f"[green]● {health.get('tools_registered', 0)} tools ready[/green]")

        self.console.print(Panel(table, title="[bold]System Status[/bold]", border_style="dim"))
        self.console.print("[dim]Type your request or /help for commands[/dim]\n")

    async def _process_input(self, user_input: str):
        start_time = datetime.now()

        with self.console.status("[dim]Thinking...[/dim]", spinner="dots", spinner_style="dim"):
            try:
                result = await self.brain.think(user_input)
            except Exception as e:
                self.console.print(f"[red]Error: {e}[/red]")
                return

        elapsed = (datetime.now() - start_time).total_seconds()

        if result.autonomy_level == AutonomyLevel.APPROVE:
            await self._handle_approval(result)
            return

        if result.autonomy_level == AutonomyLevel.ADVISE:
            await self._handle_advise(result)
            return

        self._print_response(result, elapsed)

    # ── Approval flow — clean email preview ──────────────────────────────

    async def _handle_approval(self, result: BrainResponse):
        self.console.print()

        preview = self._build_approval_preview(result)
        self.console.print(
            Panel(
                preview,
                title="[bold yellow]⚠  Ready to Send — Confirm[/bold yellow]",
                border_style="yellow",
                padding=(1, 2),
            )
        )

        approved = Confirm.ask("[bold]Send?[/bold]", default=False)
        if approved:
            with self.console.status("[dim]Sending...[/dim]", spinner="dots"):
                result = await self.brain.think_approved(result)
            self._print_response(result, 0)
        else:
            self.console.print("[dim]Cancelled.[/dim]")

    def _build_approval_preview(self, result: BrainResponse) -> str:
        """Build a clean, readable preview — no raw dicts, no JSON."""
        lines = []
        for tc in result.tool_calls:
            tool = tc.get("tool", "")
            params = tc.get("params", {})

            if tool in ("gmail_send", "gmail_draft"):
                to = params.get("to", "—")
                subject = params.get("subject", "—")
                body = params.get("body", "")

                lines.append(f"[bold]To:[/bold]       {to}")
                lines.append(f"[bold]Subject:[/bold]  {subject}")
                lines.append("")
                if body:
                    lines.append("[bold]Body:[/bold]")
                    for line in body.split("\n"):
                        lines.append(f"  {line}")

            elif tool == "gmail_reply":
                lines.append(f"[bold]Replying to:[/bold] message {params.get('message_id', '—')[:16]}...")
                body = params.get("body", "")
                if body:
                    lines.append("")
                    lines.append("[bold]Body:[/bold]")
                    for line in body.split("\n"):
                        lines.append(f"  {line}")

            elif tool == "calendar_delete":
                lines.append(f"[bold red]Delete event:[/bold red]  {params.get('event_id', '—')}")

            elif tool == "drive_download":
                lines.append(f"[bold]Download:[/bold]  {params.get('file_id', '—')}")
                lines.append(f"[bold]Save to:[/bold]   {params.get('local_path', '—')}")

            else:
                lines.append(f"[bold]{tool}[/bold]")
                for k, v in params.items():
                    if v:
                        lines.append(f"  [dim]{k}:[/dim] {v}")

        return "\n".join(lines) if lines else result.final_response

    async def _handle_advise(self, result: BrainResponse):
        self.console.print()

        # For emails in advise mode, show the same clean preview
        has_email = any(tc.get("tool") in ("gmail_send", "gmail_draft", "gmail_reply") for tc in result.tool_calls)

        if has_email:
            preview = self._build_approval_preview(result)
            title = "[bold blue]Draft — Review Before Sending[/bold blue]"
            self.console.print(Panel(preview, title=title, border_style="blue", padding=(1, 2)))
        else:
            self.console.print(
                Panel(
                    result.final_response,
                    title=f"[bold blue]Review[/bold blue] [dim]({result.gate_decision.reason})[/dim]",
                    border_style="blue",
                )
            )
            if result.tool_calls:
                self.console.print("[dim]Would execute:[/dim]")
                for tc in result.tool_calls:
                    p = tc.get("params", {})
                    safe_params = {k: v for k, v in p.items() if k != "body"}
                    self.console.print(f"  [blue]•[/blue] {tc['tool']}({safe_params})")

        action = Prompt.ask("\n[bold]Proceed?[/bold]", choices=["y", "n", "edit"], default="y")

        if action == "y":
            with self.console.status("[dim]Executing...[/dim]", spinner="dots"):
                result = await self.brain.think_approved(result)
            self._print_response(result, 0)
        elif action == "edit":
            edited = Prompt.ask("[bold]Edit body[/bold]", default=result.final_response)
            result.final_response = edited
            self._print_response(result, 0)
        else:
            self.console.print("[dim]Cancelled.[/dim]")

    def _print_response(self, result: BrainResponse, elapsed: float):
        self.console.print()
        self.console.print(
            Panel(
                result.final_response,
                title="[bold #1D9E75]JARVIS[/bold #1D9E75]",
                border_style="#0F6E56",
                padding=(1, 2),
            )
        )

        meta = []
        if elapsed > 0:
            meta.append(f"[dim]{elapsed:.1f}s[/dim]")
        meta.append(f"[dim]{result.intent_type}[/dim]")
        meta.append(f"[dim]{result.confidence:.0%} confidence[/dim]")

        if result.tool_results:
            tools_used = []
            for tr in result.tool_results:
                r = tr.get("result", {})
                # Handle both {status:} and legacy {success:} formats
                ok = r.get("status") == "success" or r.get("success") is True
                if ok:
                    tools_used.append(tr["tool"])
            if tools_used:
                meta.append(f"[dim]tools: {', '.join(tools_used)}[/dim]")

        self.console.print("  " + " · ".join(meta))

        if result.proactive_insight:
            self.console.print(f"\n  [dim yellow]→ {result.proactive_insight}[/dim yellow]")
        if result.follow_up:
            self.console.print(f"  [dim]Next: {result.follow_up}[/dim]")

    # ── Slash commands ────────────────────────────────────────────────────

    async def _cmd_help(self, _):
        table = Table(title="Commands", show_header=True, header_style="bold")
        table.add_column("Command", style="bold #5DCAA5")
        table.add_column("Description")
        table.add_row("/help",          "Show this help")
        table.add_row("/memory",        "Show memory stats")
        table.add_row("/memory <query>","Search your memories")
        table.add_row("/clear",         "Clear conversation context")
        table.add_row("/health",        "Full system health check")
        table.add_row("/reset",         "Reset session (keep long-term memory)")
        table.add_row("/google auth",   "Connect Google account")
        table.add_row("/google status", "Check Google connection")
        table.add_row("/google revoke", "Disconnect Google account")
        table.add_row("/exit",          "Exit JARVIS")
        self.console.print(table)

    async def _cmd_memory(self, user_input: str):
        parts = user_input.split(maxsplit=1)
        if len(parts) > 1:
            query = parts[1]
            results = await self.brain.memory.search(query)
            if results:
                self.console.print(f"\n[bold]Memory search: '{query}'[/bold]")
                for m in results[:5]:
                    self.console.print(
                        f"  [dim]{m['type']} | {m['metadata'].get('date', '')[:10]} | "
                        f"relevance: {m['relevance']}[/dim]"
                    )
                    self.console.print(f"  {m['content']}\n")
            else:
                self.console.print("[dim]No memories found.[/dim]")
        else:
            stats = self.brain.memory.get_stats()
            table = Table(title="Memory Stats", show_header=True)
            table.add_column("Collection")
            table.add_column("Count", justify="right")
            for col, count in stats.get("collections", {}).items():
                table.add_row(col, str(count))
            table.add_row("Short-term context", str(stats.get("short_term_messages", 0)))
            self.console.print(table)
            self.console.print("[dim]Usage: /memory <query> to search[/dim]")

    async def _cmd_clear(self, _):
        self.brain.memory.clear_short_term()
        self.console.print("[dim]Conversation context cleared.[/dim]")

    async def _cmd_health(self, _):
        with self.console.status("[dim]Running health check...[/dim]"):
            health = await self.brain.health_check()
        self.console.print_json(data=health)

    async def _cmd_reset(self, _):
        self.brain.memory.clear_short_term()
        self.brain.state.reset_session()
        self.console.print("[dim]Session reset. Long-term memory preserved.[/dim]")

    async def _cmd_google(self, user_input: str):
        from tools.google.auth import get_auth
        parts = user_input.split()
        subcommand = parts[1].lower() if len(parts) > 1 else "status"
        auth = get_auth()

        if subcommand == "auth":
            self.console.print("\n[bold]Connecting Google account...[/bold]")
            self.console.print("[dim]This will open your browser for OAuth consent.[/dim]")

            creds_path = "data/google_credentials.json"
            if not os.path.exists(creds_path):
                self.console.print(
                    Panel(
                        "Missing [bold]data/google_credentials.json[/bold]\n\n"
                        "To get this file:\n"
                        "1. Go to console.cloud.google.com\n"
                        "2. Create a project → Enable Calendar, Gmail, Drive APIs\n"
                        "3. APIs & Services → Credentials → Create OAuth 2.0 Client ID\n"
                        "4. Application type: Desktop app\n"
                        "5. Download JSON → save as [bold]data/google_credentials.json[/bold]\n\n"
                        "Then run [bold]/google auth[/bold] again.",
                        title="[yellow]Setup Required[/yellow]",
                        border_style="yellow",
                    )
                )
                return

            with self.console.status("[dim]Opening browser for Google login...[/dim]"):
                success = auth.authenticate()

            if success:
                self.console.print("[green]✓ Google account connected.[/green]")
                self.console.print("[dim]Calendar, Gmail, and Drive are now available.[/dim]")
            else:
                self.console.print("[red]✗ Authentication failed.[/red]")

        elif subcommand == "status":
            try:
                success = auth.authenticate()
                if success:
                    self.console.print("[green]● Google: Connected[/green]")
                    self.console.print("[dim]  Calendar · Gmail · Drive — all available[/dim]")
                else:
                    self.console.print("[yellow]○ Google: Not connected[/yellow]")
                    self.console.print("[dim]  Run /google auth to connect[/dim]")
            except Exception:
                self.console.print("[yellow]○ Google: Not connected[/yellow]")
                self.console.print("[dim]  Run /google auth to connect[/dim]")

        elif subcommand == "revoke":
            auth.revoke()
            self.console.print("[dim]Google account disconnected. Token deleted.[/dim]")
        else:
            self.console.print("[dim]Usage: /google auth | /google status | /google revoke[/dim]")

    async def _cmd_exit(self, _):
        self.console.print("\n[bold #1D9E75]JARVIS offline.[/bold #1D9E75]\n")
        sys.exit(0)
