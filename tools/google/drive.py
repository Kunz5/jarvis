"""
JARVIS Google Drive Tool
Search, read, upload, create docs, list folders, download files.
"""

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from tools.google.auth import get_auth
from tools.registry import ToolResult


MIME_TYPES = {
    "folder": "application/vnd.google-apps.folder",
    "doc": "application/vnd.google-apps.document",
    "sheet": "application/vnd.google-apps.spreadsheet",
    "slide": "application/vnd.google-apps.presentation",
    "pdf": "application/pdf",
    "txt": "text/plain",
    "md": "text/markdown",
}

EXPORT_MIME = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}


def _format_file(f: dict) -> str:
    """Format a Drive file entry for display."""
    name = f.get("name", "unnamed")
    mime = f.get("mimeType", "")
    modified = f.get("modifiedTime", "")
    size = f.get("size", "")
    file_id = f.get("id", "")

    # Friendly type label
    type_map = {
        "application/vnd.google-apps.folder": "📁 Folder",
        "application/vnd.google-apps.document": "📝 Doc",
        "application/vnd.google-apps.spreadsheet": "📊 Sheet",
        "application/vnd.google-apps.presentation": "📋 Slides",
        "application/pdf": "📄 PDF",
        "text/plain": "📄 Text",
    }
    type_label = type_map.get(mime, "📎 File")

    # Format date
    try:
        dt = datetime.fromisoformat(modified.replace("Z", "+00:00"))
        date_fmt = dt.strftime("%d %b %Y")
    except Exception:
        date_fmt = modified[:10] if modified else ""

    size_str = f" · {int(size) // 1024}KB" if size else ""
    return f"• {type_label} {name} [{date_fmt}{size_str}]\n  id: {file_id}"


class DriveTool:

    @staticmethod
    def list_files(
        folder_id: str = "root",
        max_results: int = 20,
        order_by: str = "modifiedTime desc",
    ) -> dict:
        """List files in a Drive folder."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated. Run /google auth first.")

            service = auth.get_drive()
            query = f"'{folder_id}' in parents and trashed = false"

            result = service.files().list(
                q=query,
                pageSize=max_results,
                orderBy=order_by,
                fields="files(id, name, mimeType, modifiedTime, size)",
            ).execute()

            files = result.get("files", [])
            if not files:
                return ToolResult.ok("No files found in this folder.")

            lines = [f"Drive files ({len(files)} shown):\n"]
            for f in files:
                lines.append(_format_file(f))
                lines.append("")

            return ToolResult.ok("\n".join(lines))

        except Exception as e:
            return ToolResult.err(f"List files failed: {e}")

    @staticmethod
    def search_files(
        query: str,
        max_results: int = 10,
        file_type: str = "",
    ) -> dict:
        """Search Google Drive for files by name or content."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()

            # Build query
            search_q = f"name contains '{query}' and trashed = false"
            if file_type and file_type in MIME_TYPES:
                search_q += f" and mimeType = '{MIME_TYPES[file_type]}'"

            result = service.files().list(
                q=search_q,
                pageSize=max_results,
                orderBy="modifiedTime desc",
                fields="files(id, name, mimeType, modifiedTime, size, parents)",
            ).execute()

            files = result.get("files", [])
            if not files:
                return ToolResult.ok(f"No files found matching '{query}'.")

            lines = [f"Drive search results for '{query}':\n"]
            for f in files:
                lines.append(_format_file(f))
                lines.append("")

            return ToolResult.ok("\n".join(lines))

        except Exception as e:
            return ToolResult.err(f"Search failed: {e}")

    @staticmethod
    def read_file(file_id: str) -> dict:
        """Read the content of a Google Doc, Sheet, or text file."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()

            # Get file metadata first
            meta = service.files().get(
                fileId=file_id,
                fields="name, mimeType, size",
            ).execute()

            name = meta.get("name", "file")
            mime = meta.get("mimeType", "")

            # Google Workspace files — export as text
            if mime in EXPORT_MIME:
                content = service.files().export(
                    fileId=file_id,
                    mimeType=EXPORT_MIME[mime],
                ).execute()
                text = content.decode("utf-8", errors="replace")
            else:
                # Binary/text files — download directly
                content = service.files().get_media(fileId=file_id).execute()
                try:
                    text = content.decode("utf-8", errors="replace")
                except Exception:
                    return ToolResult.err("File is binary and cannot be read as text.")

            # Cap at 8K chars
            text_preview = text[:8000]
            if len(text) > 8000:
                text_preview += "\n\n[truncated — file continues...]"

            return ToolResult.ok(f"File: {name}\n\n{text_preview}")

        except Exception as e:
            return ToolResult.err(f"Read file failed: {e}")

    @staticmethod
    def upload_file(
        local_path: str,
        folder_id: str = "",
        new_name: str = "",
    ) -> dict:
        """Upload a local file to Google Drive."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            from googleapiclient.http import MediaFileUpload

            service = auth.get_drive()
            local_path = os.path.expanduser(local_path)

            if not os.path.exists(local_path):
                return ToolResult.err(f"File not found: {local_path}")

            file_name = new_name or Path(local_path).name
            ext = Path(local_path).suffix.lower()

            # Determine MIME type
            mime_map = {
                ".pdf": "application/pdf",
                ".txt": "text/plain",
                ".md": "text/markdown",
                ".py": "text/x-python",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
            }
            mime = mime_map.get(ext, "application/octet-stream")

            meta = {"name": file_name}
            if folder_id:
                meta["parents"] = [folder_id]

            media = MediaFileUpload(local_path, mimetype=mime, resumable=True)
            uploaded = service.files().create(
                body=meta,
                media_body=media,
                fields="id, name, webViewLink",
            ).execute()

            return ToolResult.ok(
                f"Uploaded: {uploaded['name']}\n"
                f"  ID: {uploaded['id']}\n"
                f"  Link: {uploaded.get('webViewLink', '')}"
            )

        except Exception as e:
            return ToolResult.err(f"Upload failed: {e}")

    @staticmethod
    def create_doc(
        title: str,
        content: str = "",
        folder_id: str = "",
    ) -> dict:
        """Create a new Google Doc."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()

            meta = {
                "name": title,
                "mimeType": "application/vnd.google-apps.document",
            }
            if folder_id:
                meta["parents"] = [folder_id]

            doc = service.files().create(
                body=meta,
                fields="id, name, webViewLink",
            ).execute()

            link = doc.get("webViewLink", "")
            doc_id = doc.get("id", "")

            # Write initial content if provided
            if content:
                from googleapiclient.discovery import build as gbuild
                docs_service = gbuild("docs", "v1", credentials=auth._creds)
                docs_service.documents().batchUpdate(
                    documentId=doc_id,
                    body={
                        "requests": [{
                            "insertText": {
                                "location": {"index": 1},
                                "text": content,
                            }
                        }]
                    },
                ).execute()

            return ToolResult.ok(
                f"Doc created: '{title}'\n"
                f"  ID: {doc_id}\n"
                f"  Link: {link}"
            )

        except Exception as e:
            return ToolResult.err(f"Create doc failed: {e}")

    @staticmethod
    def create_folder(name: str, parent_id: str = "") -> dict:
        """Create a folder in Drive."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()
            meta = {
                "name": name,
                "mimeType": "application/vnd.google-apps.folder",
            }
            if parent_id:
                meta["parents"] = [parent_id]

            folder = service.files().create(
                body=meta,
                fields="id, name",
            ).execute()

            return ToolResult.ok(
                f"Folder created: '{folder['name']}' (id: {folder['id']})"
            )

        except Exception as e:
            return ToolResult.err(f"Create folder failed: {e}")

    @staticmethod
    def download_file(file_id: str, local_path: str) -> dict:
        """Download a Drive file to local disk."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()
            local_path = os.path.expanduser(local_path)

            meta = service.files().get(
                fileId=file_id, fields="name, mimeType"
            ).execute()
            mime = meta.get("mimeType", "")

            if mime in EXPORT_MIME:
                content = service.files().export(
                    fileId=file_id, mimeType=EXPORT_MIME[mime]
                ).execute()
            else:
                content = service.files().get_media(fileId=file_id).execute()

            os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(content if isinstance(content, bytes) else content.encode())

            return ToolResult.ok(f"Downloaded to: {local_path}")

        except Exception as e:
            return ToolResult.err(f"Download failed: {e}")

    @staticmethod
    def get_storage_info() -> dict:
        """Get Drive storage usage."""
        try:
            auth = get_auth()
            if not auth.is_authenticated():
                return ToolResult.err("Google not authenticated.")

            service = auth.get_drive()
            about = service.about().get(fields="storageQuota").execute()
            quota = about.get("storageQuota", {})

            used = int(quota.get("usage", 0))
            total = int(quota.get("limit", 0))

            def fmt_gb(b):
                return f"{b / 1e9:.1f} GB"

            if total:
                pct = used / total * 100
                return ToolResult.ok(
                    f"Drive storage: {fmt_gb(used)} used of {fmt_gb(total)} ({pct:.0f}%)"
                )
            return ToolResult.ok(f"Drive storage: {fmt_gb(used)} used (unlimited)")

        except Exception as e:
            return ToolResult.err(f"Storage info failed: {e}")
