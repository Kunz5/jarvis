"""
JARVIS Gmail Tool
Read inbox, search emails, draft, send, reply, label, archive.
Sending is gated at APPROVE level — requires explicit user confirmation.
"""

import base64
import json
import re
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

from tools.google.auth import get_auth
from tools.registry import ToolResult


def _decode_body(payload: dict) -> str:
    """Recursively extract plain text body from email payload."""
    mime_type = payload.get("mimeType", "")
    body = payload.get("body", {})
    data = body.get("data", "")

    if mime_type == "text/plain" and data:
        try:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="replace")
        except Exception:
            return ""

    # Recurse into parts
    for part in payload.get("parts", []):
        result = _decode_body(part)
        if result:
            return result

    return ""


def _format_email(msg: dict, include_body: bool = False) -> str:
    """Format an email for display."""
    payload = msg.get("payload", {})
    headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}

    subject = headers.get("subject", "(no subject)")
    sender = headers.get("from", "unknown")
    date = headers.get("date", "")
    msg_id = msg.get("id", "")

    # Parse sender name
    name_match = re.match(r"^(.+?)\s*<", sender)
    sender_display = name_match.group(1).strip() if name_match else sender

    # Format date
    try:
        dt = datetime.strptime(date[:25], "%a, %d %b %Y %H:%M:%S")
        date_fmt = dt.strftime("%d %b %H:%M")
    except Exception:
        date_fmt = date[:16] if date else ""

    lines = [f"• [{date_fmt}] {sender_display}: {subject}"]
    lines.append(f"  id: {msg_id}")

    if include_body:
        body = _decode_body(payload)
        if body:
            # Trim and clean
            body_clean = re.sub(r"\n{3,}", "\n\n", body.strip())
            lines.append(f"\n{body_clean[:2000]}")

    return "\n".join(lines)


def _build_message(
    to: str,
    subject: str,
    body: str,
    reply_to_id: str = "",
    thread_id: str = "",
) -> dict:
    """Build a Gmail API message object."""
    msg = MIMEMultipart("alternative")
    msg["to"] = to
    msg["subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    result = {"raw": raw}

    if thread_id:
        result["threadId"] = thread_id

    return result


class GmailTool:

    @staticmethod
    def list_inbox(
        max_results: int = 10,
        label: str = "INBOX",
        unread_only: bool = False,
    ) -> dict:
        """List recent emails from inbox."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated. Run /google auth first.")

            service = auth.get_gmail()
            query = "is:unread" if unread_only else ""

            result = service.users().messages().list(
                userId="me",
                labelIds=[label],
                maxResults=max_results,
                q=query,
            ).execute()

            messages = result.get("messages", [])
            if not messages:
                label_str = "unread " if unread_only else ""
                return ToolResult.ok(f"No {label_str}emails in {label}.")

            lines = [f"{'Unread ' if unread_only else ''}Inbox ({len(messages)} shown):\n"]
            for m in messages:
                full = service.users().messages().get(
                    userId="me",
                    id=m["id"],
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                ).execute()
                lines.append(_format_email(full))
                lines.append("")

            return ToolResult.ok("\n".join(lines))

        except Exception as e:
            return ToolResult.err(f"List inbox failed: {e}")

    @staticmethod
    def search_emails(
        query: str,
        max_results: int = 8,
    ) -> dict:
        """Search emails using Gmail query syntax."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()

            result = service.users().messages().list(
                userId="me",
                q=query,
                maxResults=max_results,
            ).execute()

            messages = result.get("messages", [])
            if not messages:
                return ToolResult.ok(f"No emails matching: '{query}'")

            lines = [f"Search results for '{query}':\n"]
            for m in messages:
                full = service.users().messages().get(
                    userId="me",
                    id=m["id"],
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                ).execute()
                lines.append(_format_email(full))
                lines.append("")

            return ToolResult.ok("\n".join(lines))

        except Exception as e:
            return ToolResult.err(f"Search failed: {e}")

    @staticmethod
    def read_email(message_id: str) -> dict:
        """Read the full content of a specific email."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()

            msg = service.users().messages().get(
                userId="me",
                id=message_id,
                format="full",
            ).execute()

            return ToolResult.ok(_format_email(msg, include_body=True))

        except Exception as e:
            return ToolResult.err(f"Read email failed: {e}")

    @staticmethod
    def draft_email(
        to: str,
        subject: str,
        body: str,
    ) -> dict:
        """Save an email as a draft (does NOT send)."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()
            message = _build_message(to, subject, body)

            draft = service.users().drafts().create(
                userId="me",
                body={"message": message},
            ).execute()

            draft_id = draft.get("id", "")
            return ToolResult.ok(
                f"Draft saved.\n"
                f"  To: {to}\n"
                f"  Subject: {subject}\n"
                f"  Draft ID: {draft_id}\n"
                f"  Use send_email with draft_id='{draft_id}' to send."
            )

        except Exception as e:
            return ToolResult.err(f"Draft failed: {e}")

    @staticmethod
    def send_email(
        to: str,
        subject: str,
        body: str,
        draft_id: str = "",
    ) -> dict:
        """
        Send an email.
        AUTONOMY: This tool is in the APPROVE list — always requires user confirmation.
        """
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()

            if draft_id:
                # Send existing draft
                result = service.users().drafts().send(
                    userId="me",
                    body={"id": draft_id},
                ).execute()
            else:
                message = _build_message(to, subject, body)
                result = service.users().messages().send(
                    userId="me",
                    body=message,
                ).execute()

            return ToolResult.ok(
                f"Email sent.\n"
                f"  To: {to}\n"
                f"  Subject: {subject}\n"
                f"  Message ID: {result.get('id', '')}"
            )

        except Exception as e:
            return ToolResult.err(f"Send failed: {e}")

    @staticmethod
    def reply_email(
        message_id: str,
        body: str,
        send_immediately: bool = False,
    ) -> dict:
        """
        Draft a reply to an email.
        If send_immediately=True, goes through APPROVE gate.
        """
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()

            # Fetch original to get thread and reply headers
            original = service.users().messages().get(
                userId="me",
                id=message_id,
                format="metadata",
                metadataHeaders=["From", "Subject", "Message-ID"],
            ).execute()

            payload = original.get("payload", {})
            headers = {h["name"].lower(): h["value"] for h in payload.get("headers", [])}
            thread_id = original.get("threadId", "")
            to = headers.get("from", "")
            original_subject = headers.get("subject", "")
            subject = original_subject if original_subject.startswith("Re:") else f"Re: {original_subject}"

            message = _build_message(to, subject, body, thread_id=thread_id)

            if send_immediately:
                result = service.users().messages().send(
                    userId="me", body=message
                ).execute()
                return ToolResult.ok(f"Reply sent to {to}.")
            else:
                draft = service.users().drafts().create(
                    userId="me",
                    body={"message": message},
                ).execute()
                return ToolResult.ok(
                    f"Reply drafted to {to}.\n"
                    f"  Subject: {subject}\n"
                    f"  Draft ID: {draft.get('id', '')}"
                )

        except Exception as e:
            return ToolResult.err(f"Reply failed: {e}")

    @staticmethod
    def archive_email(message_id: str) -> dict:
        """Archive an email (remove from inbox)."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()
            service.users().messages().modify(
                userId="me",
                id=message_id,
                body={"removeLabelIds": ["INBOX"]},
            ).execute()

            return ToolResult.ok("Email archived.")

        except Exception as e:
            return ToolResult.err(f"Archive failed: {e}")

    @staticmethod
    def mark_read(message_id: str) -> dict:
        """Mark email as read."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()
            service.users().messages().modify(
                userId="me",
                id=message_id,
                body={"removeLabelIds": ["UNREAD"]},
            ).execute()

            return ToolResult.ok("Marked as read.")

        except Exception as e:
            return ToolResult.err(f"Mark read failed: {e}")

    @staticmethod
    def get_unread_count() -> dict:
        """Get count of unread emails."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_gmail()
            result = service.users().labels().get(
                userId="me", id="INBOX"
            ).execute()

            unread = result.get("messagesUnread", 0)
            total = result.get("messagesTotal", 0)

            return ToolResult.ok(
                f"Inbox: {unread} unread / {total} total"
            )

        except Exception as e:
            return ToolResult.err(f"Count failed: {e}")
