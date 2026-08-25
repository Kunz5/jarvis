"""
JARVIS Input Polisher
Cleans up user input before processing:
  - Fixes punctuation and capitalization
  - Corrects obvious grammar (bare 'i' → 'I')
  - Preserves ALL content and intent exactly
  - Does NOT corrupt emails, URLs, or technical strings

Two tools:
  polish_punctuation()  — fast deterministic cleanup, no LLM
  EmailParser.parse()   — extracts to/subject/body from natural language
"""

import re
from typing import Optional


class EmailParser:
    """
    Pure regex/heuristic email field extractor.
    Handles every natural format a human would type.
    No LLM needed — used by IntentRouter before any LLM call.
    """

    @classmethod
    def parse(cls, text: str) -> dict:
        """
        Extract to, subject, body from natural language input.

        Handles:
          "send email to x@y.com Subject 'Hello' body 'Hi there'"
          "email x@y.com with subject JARVIS and body Hello this is JARVIS"
          "send x@y.com Subject: Test Body: message here"
          "write to x@y.com about the project: here's what happened"
          "compose to x@y.com titled 'Re: Meeting' saying 'I'll be there'"
        """
        t = text.strip()

        result = {
            "to":      cls._extract_to(t),
            "subject": cls._extract_subject(t),
            "body":    cls._extract_body(t),
        }

        # Trim quotes and whitespace
        for k in ("to", "subject", "body"):
            if result[k]:
                result[k] = result[k].strip().strip('"\'')

        return result

    @classmethod
    def _extract_to(cls, text: str) -> str:
        # Email address anywhere in text — highest priority
        m = re.search(r'\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b', text)
        if m:
            return m.group(1)
        # "to FirstName LastName" as fallback
        m = re.search(r'\b(?:to|email|mail)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)\b', text)
        if m:
            return m.group(1)
        return ""

    @classmethod
    def _extract_subject(cls, text: str) -> str:
        patterns = [
            # Subject "quoted"
            r'[Ss]ubject\s*[:\-]?\s*["\']([^"\']+)["\']',
            # Subject: unquoted until body/saying/end
            r'[Ss]ubject\s*[:\-]\s*([^\n]+?)(?:\s+[Bb]ody\b|\s+[Ss]aying\b|\s*$)',
            # subject word ... body word
            r'[Ss]ubject\s+([^\n,]+?)(?:\s+(?:body|saying|and\s+body)\b)',
            # titled/about/re: "quoted"
            r'(?:titled?|about|re:|regarding)\s+["\']([^"\']+)["\']',
            # titled/about unquoted until end/body
            r'(?:titled?|about|regarding)\s+([^\n,]+?)(?:\s+(?:body|saying|and)\b|\s*$)',
        ]
        for pat in patterns:
            m = re.search(pat, text)
            if m:
                s = m.group(1).strip().strip('"\'')
                if s:
                    return s
        return ""

    @classmethod
    def _extract_body(cls, text: str) -> str:
        # Explicit body markers — quoted
        m = re.search(r'[Bb]ody\s*[:\-]?\s*["\'](.+?)["\']\s*$', text, re.DOTALL)
        if m and len(m.group(1).strip()) > 3:
            return m.group(1).strip()

        # Explicit body markers — unquoted to end
        m = re.search(r'[Bb]ody\s*[:\-]\s*(.+?)(?:\s*$)', text, re.DOTALL | re.IGNORECASE)
        if m and len(m.group(1).strip()) > 3:
            return m.group(1).strip()

        # "saying / message / content / text: ..."
        m = re.search(r'(?:saying|message|content|text)[:\s]+["\']?(.+?)["\']?(?:\s*$)', text, re.DOTALL | re.IGNORECASE)
        if m and len(m.group(1).strip()) > 3:
            return m.group(1).strip()

        # Fallback: everything after the subject
        subj = cls._extract_subject(text)
        if subj:
            # If subject contains a colon (e.g. 'project update: body text'), split there
            if ':' in subj:
                colon_pos = subj.find(':')
                body_candidate = subj[colon_pos + 1:].strip()
                subj_clean = subj[:colon_pos].strip()
                if len(body_candidate) > 10:
                    return body_candidate
            subj_pos = text.find(subj)
            if subj_pos != -1:
                after = text[subj_pos + len(subj):].strip()
                after = re.sub(r'^[,\.\s]*(and\s+)?(?:body|saying|message)[:\s]*', '', after, flags=re.IGNORECASE).strip()
                if len(after) > 10:
                    return after

        return ""

    @classmethod
    def is_complete(cls, params: dict) -> bool:
        """True if we have enough to send/draft without asking."""
        return bool(params.get("to")) and bool(params.get("body"))


def polish_punctuation(text: str) -> str:
    """
    Fast deterministic punctuation/capitalization cleanup.
    Safe: preserves emails, URLs, quoted strings, technical content.
    No LLM. Runs on every input before the brain processes it.
    """
    if not text or len(text.strip()) < 3:
        return text

    t = text.strip()

    # 1. Protect emails and URLs from being mangled
    #    Replace them with placeholders, restore at end
    protected = {}
    counter = [0]

    def protect(m):
        key = f"__PROTECTED_{counter[0]}__"
        protected[key] = m.group(0)
        counter[0] += 1
        return key

    # Protect email addresses
    t = re.sub(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}', protect, t)
    # Protect URLs
    t = re.sub(r'https?://\S+', protect, t)
    # Protect quoted strings (preserve content inside quotes exactly)
    t = re.sub(r'"[^"]*"', protect, t)
    t = re.sub(r"'[^']*'", protect, t)

    # 2. Fix multiple spaces
    t = re.sub(r'  +', ' ', t)

    # 3. Capitalize first character
    if t and t[0].islower():
        t = t[0].upper() + t[1:]

    # 4. Fix standalone 'i' → 'I' (not part of a word)
    t = re.sub(r'\bi\b', 'I', t)

    # 5. Fix missing space after punctuation (only safe cases — not inside numbers)
    t = re.sub(r'([,;:])(?=[a-zA-Z])', r'\1 ', t)

    # 6. Remove space before punctuation
    t = re.sub(r'\s+([,!?;:])', r'\1', t)

    # 7. Restore protected strings
    for key, val in protected.items():
        t = t.replace(key, val)

    return t.strip()
