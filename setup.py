#!/usr/bin/env python3
"""
JARVIS Setup Script
Run this once to install dependencies, download Ollama models, and verify the system.
Usage: python setup.py
"""

import subprocess
import sys
import os
import platform
import json


def run(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {cmd}")
    return subprocess.run(cmd, shell=True, check=check, capture_output=True, text=True)


def print_step(step: str):
    print(f"\n{'─'*50}")
    print(f"  {step}")
    print(f"{'─'*50}")


def main():
    print("\n╔══════════════════════════════════════╗")
    print("║      JARVIS Setup & Installation     ║")
    print("╚══════════════════════════════════════╝\n")

    # ─── Step 1: Python check ────────────────────
    print_step("Step 1: Checking Python version")
    version = sys.version_info
    if version.major < 3 or version.minor < 10:
        print(f"  ✗ Python 3.10+ required. Found: {sys.version}")
        sys.exit(1)
    print(f"  ✓ Python {version.major}.{version.minor}.{version.micro}")

    # ─── Step 2: Install Python dependencies ────
    print_step("Step 2: Installing Python dependencies")
    result = run(
        f"{sys.executable} -m pip install -r requirements.txt --break-system-packages -q",
        check=False,
    )
    if result.returncode == 0:
        print("  ✓ All packages installed")
    else:
        # Try without --break-system-packages (works in venv)
        result2 = run(
            f"{sys.executable} -m pip install -r requirements.txt -q",
            check=False,
        )
        if result2.returncode == 0:
            print("  ✓ All packages installed")
        else:
            print(f"  ✗ pip install failed:\n{result2.stderr}")
            print("  → Try: python -m venv venv && source venv/bin/activate && python setup.py")

    # ─── Step 3: Check Ollama ────────────────────
    print_step("Step 3: Checking Ollama")
    ollama_check = run("ollama --version", check=False)
    if ollama_check.returncode != 0:
        print("  ✗ Ollama not found.")
        system = platform.system()
        if system == "Linux":
            print("  → Installing Ollama...")
            run("curl -fsSL https://ollama.com/install.sh | sh")
        elif system == "Darwin":
            print("  → Install from: https://ollama.com/download")
        elif system == "Windows":
            print("  → Install from: https://ollama.com/download")
        print("  → After installing, run: ollama serve (in a separate terminal)")
    else:
        print(f"  ✓ Ollama: {ollama_check.stdout.strip()}")

        # ─── Step 4: Download recommended model ─────
        print_step("Step 4: Pulling recommended model (qwen2.5:14b)")
        print("  This downloads ~9GB. Starting download...")
        print("  (You can use qwen3.5:35b-a3b for best quality — ~22GB)")

        choice = input("  Pull qwen2.5:14b now? [Y/n]: ").strip().lower()
        if choice != "n":
            result = run("ollama pull qwen2.5:14b", check=False)
            if result.returncode == 0:
                print("  ✓ qwen2.5:14b ready")
            else:
                print(f"  ✗ Pull failed. Make sure 'ollama serve' is running.")

        # Fast model
        choice2 = input("  Also pull llama3.1:8b (fast/lightweight)? [Y/n]: ").strip().lower()
        if choice2 != "n":
            run("ollama pull llama3.1:8b", check=False)

    # ─── Step 5: Create directories ─────────────
    print_step("Step 5: Creating data directories")
    os.makedirs("data/memory", exist_ok=True)
    os.makedirs(os.path.expanduser("~/jarvis_notes"), exist_ok=True)
    print("  ✓ data/memory")
    print("  ✓ ~/jarvis_notes")

    # ─── Step 6: Create .env ─────────────────────
    print_step("Step 6: Environment setup")
    if not os.path.exists(".env"):
        import shutil
        shutil.copy(".env.example", ".env")
        print("  ✓ .env created from template")
    else:
        print("  ✓ .env already exists")

    # ─── Step 7: Edit user profile ───────────────
    print_step("Step 7: Personalize your profile")
    print("  Edit config/settings.py → USER_PROFILE to set your name, subjects, goals.")
    print("  JARVIS loads this on every boot so it always knows who you are.")

    # ─── Done ─────────────────────────────────────
    print("\n" + "═"*50)
    print("  JARVIS setup complete!")
    print("═"*50)
    print("\n  To start JARVIS:")
    print("  1. In terminal 1: ollama serve")
    print("  2. In terminal 2: python main.py")
    print("\n  First run will initialize memory (~30s).")
    print("  Subsequent starts will be fast.\n")


if __name__ == "__main__":
    main()
