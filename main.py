#!/usr/bin/env python3
"""
JARVIS - Personal AI Operating System
Phase 1: Brain + CLI + Memory + Autonomy Gate
"""

import os
from dotenv import load_dotenv

load_dotenv()
print("GROQ:", os.getenv("GROQ_API_KEY"))  # 🔥 THIS LINE FIXES EVERYTHING

import asyncio
import sys
from interface.cli import CLI


async def main():
    cli = CLI()
    await cli.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nJARVIS offline. Goodbye.")
        sys.exit(0)