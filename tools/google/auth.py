"""
JARVIS Google Auth Manager
Handles OAuth2 flow, token storage, refresh, and multi-scope authentication.
One auth instance shared across Calendar, Gmail, and Drive tools.
"""

import json
import os
import webbrowser
from pathlib import Path
from typing import Optional

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build


# All scopes needed for Phase 2
SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.file",
    "https://www.googleapis.com/auth/drive.metadata.readonly",
]

TOKEN_PATH = Path("data/google_token.json")
CREDENTIALS_PATH = Path("data/google_credentials.json")


class GoogleAuth:
    def __init__(self):
        self._creds: Optional[Credentials] = None
        self._services: dict = {}

    def is_authenticated(self) -> bool:
        return self._creds is not None and self._creds.valid

    def authenticate(self) -> bool:
        """
        Run OAuth2 flow. Opens browser for first-time auth.
        Subsequent calls use stored + auto-refreshed tokens.
        """
        creds = None

        # Load stored token
        if TOKEN_PATH.exists():
            creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)

        # Refresh or re-authenticate
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                try:
                    creds.refresh(Request())
                except Exception:
                    creds = None

            if not creds:
                if not CREDENTIALS_PATH.exists():
                    return False

                flow = InstalledAppFlow.from_client_secrets_file(
                    str(CREDENTIALS_PATH), SCOPES
                )
                creds = flow.run_local_server(
                    port=0,
                    prompt="consent",
                    access_type="offline",
                )

            # Save token for future use
            TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_PATH.write_text(creds.to_json())

        self._creds = creds
        return True

    def get_service(self, service_name: str, version: str):
        """Get or build a Google API service client."""
        key = f"{service_name}_{version}"
        if key not in self._services:
            if not self._creds or not self._creds.valid:
                raise RuntimeError("Not authenticated. Call authenticate() first.")
            self._services[key] = build(
                service_name, version, credentials=self._creds
            )
        return self._services[key]

    def get_calendar(self):
        return self.get_service("calendar", "v3")

    def get_gmail(self):
        return self.get_service("gmail", "v1")

    def get_drive(self):
        return self.get_service("drive", "v3")

    def revoke(self):
        """Remove stored credentials."""
        if TOKEN_PATH.exists():
            TOKEN_PATH.unlink()
        self._creds = None
        self._services.clear()


# Singleton — shared across all Google tools
_auth_instance: Optional[GoogleAuth] = None


def get_auth() -> GoogleAuth:
    global _auth_instance
    if _auth_instance is None:
        _auth_instance = GoogleAuth()
    return _auth_instance
