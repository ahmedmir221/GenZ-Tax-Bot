"""
GenZ Tax Bot — One-Click Launcher 🚀
====================================
Run this file and it handles EVERYTHING:
  1. Checks Python dependencies (installs missing ones)
  2. Starts Ollama daemon if not running
  3. Pulls llama3 model if not downloaded
  4. Builds the ChromaDB vector store if missing
  5. Launches the Streamlit app

Usage:
    python run.py
"""

import subprocess
import sys
import os
import time
import shutil

# Fix Windows console encoding for emoji support
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.system("chcp 65001 >nul 2>&1")

# ── ANSI colors for pretty terminal output
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(emoji, msg, color=RESET):
    print(f"{color}{BOLD}{emoji}  {msg}{RESET}")


def run_cmd(cmd, check=True, capture=False):
    """Run a shell command, optionally capturing output."""
    return subprocess.run(
        cmd, shell=True, cwd=PROJECT_DIR,
        check=check,
        capture_output=capture,
        text=True,
    )


# ==============================================================================
# STEP 1: Check & install Python dependencies
# ==============================================================================

def check_dependencies():
    log("📦", "Checking Python dependencies...", CYAN)

    required = [
        "streamlit",
        "langchain",
        "langchain_core",
        "langchain_community",
        "langchain_ollama",
        "chromadb",
        "sentence_transformers",
        "httpx",
        "pypdf",         # Fast native PDF parsing library
    ]

    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    # Map import names to pip package names
    pip_names = {
        "langchain_core":      "langchain-core",
        "langchain_community": "langchain-community",
        "langchain_ollama":    "langchain-ollama",
        "sentence_transformers": "sentence-transformers",
        "pypdf":               "pypdf",
    }

    if missing:
        log("⬇️", f"Installing {len(missing)} missing package(s): {', '.join(missing)}", YELLOW)
        pip_pkgs = [pip_names.get(m, m) for m in missing]
        run_cmd(f'"{sys.executable}" -m pip install {" ".join(pip_pkgs)}')
        log("✅", "Dependencies installed!", GREEN)
    else:
        log("✅", "All dependencies present!", GREEN)


# ==============================================================================
# STEP 2: Ensure Ollama is running
# ==============================================================================

def check_ollama():
    log("🦙", "Checking Ollama status...", CYAN)

    # Check if ollama command exists
    ollama_path = shutil.which("ollama")
    if not ollama_path:
        log("❌", "Ollama is NOT installed!", RED)
        print(f"\n{YELLOW}   👉 Download it from: https://ollama.com/download{RESET}")
        print(f"{YELLOW}   👉 Install it, then re-run this script.{RESET}\n")
        sys.exit(1)

    # Check if Ollama daemon is running
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=3)
        if r.status_code == 200:
            log("✅", "Ollama is running!", GREEN)
            return
    except Exception:
        pass

    # Try to start Ollama in background
    log("🔄", "Starting Ollama daemon...", YELLOW)
    if sys.platform == "win32":
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    else:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    # Wait for it to come up
    for i in range(15):
        time.sleep(1)
        try:
            import httpx
            r = httpx.get("http://localhost:11434/api/tags", timeout=2)
            if r.status_code == 200:
                log("✅", "Ollama started successfully!", GREEN)
                return
        except Exception:
            pass

    log("❌", "Could not start Ollama. Please run 'ollama serve' manually.", RED)
    sys.exit(1)


# ==============================================================================
# STEP 3: Ensure llama3 model is pulled
# ==============================================================================

def check_model():
    log("🧠", "Checking if llama3 model is downloaded...", CYAN)

    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]

        has_llama3 = any("llama3" in m for m in models)
        if has_llama3:
            log("✅", f"llama3 found! Models available: {', '.join(models[:5])}", GREEN)
            return
    except Exception:
        pass

    log("⬇️", "Pulling llama3 model (this may take a few minutes on first run)...", YELLOW)
    run_cmd("ollama pull llama3")
    log("✅", "llama3 model downloaded!", GREEN)


# ==============================================================================
# STEP 4: Build ChromaDB if missing
# ==============================================================================

def check_vector_db():
    log("🗄️", "Checking vector database...", CYAN)

    db_path = os.path.join(PROJECT_DIR, "tax_db")
    if os.path.isdir(db_path) and os.listdir(db_path):
        log("✅", "ChromaDB vector store found!", GREEN)
        return

    # Check if the new 'Official Documents' folder exists and has files
    docs_dir = os.path.join(PROJECT_DIR, "Official Documents")
    
    if not os.path.isdir(docs_dir):
        log("❌", "'Official Documents' directory missing!", RED)
        print(f"\n{YELLOW}   👉 Please create the directory at: {docs_dir}{RESET}")
        print(f"{YELLOW}   👉 Put your official tax PDFs inside it and re-run.{RESET}\n")
        sys.exit(1)
        
    pdf_files = [f for f in os.listdir(docs_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        log("❌", "No PDF files found in './Official Documents'!", RED)
        print(f"\n{YELLOW}   👉 Drop your 13+ official tax PDFs inside the folder.{RESET}\n")
        sys.exit(1)

    log("🔨", f"Building vector database from {len(pdf_files)} PDFs (first time only)...", YELLOW)
    build_script = os.path.join(PROJECT_DIR, "build_db.py")
    if os.path.exists(build_script):
        run_cmd(f'"{sys.executable}" "{build_script}"')
    else:
        log("❌", "build_db.py not found!", RED)
        sys.exit(1)
    log("✅", "Vector database built!", GREEN)


# ==============================================================================
# STEP 5: Launch Streamlit
# ==============================================================================

def launch_app():
    log("🚀", "Launching GenZ Tax Bot...", CYAN)
    print(f"\n{GREEN}{BOLD}{'='*50}")
    print(f"   💸 GenZ Tax Bot is starting up!")
    print(f"   📍 Open: http://localhost:8501")
    print(f"{'='*50}{RESET}\n")

    app_path = os.path.join(PROJECT_DIR, "app.py")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", app_path,
         "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        cwd=PROJECT_DIR,
    )


# ==============================================================================
# MAIN
# ==============================================================================

if __name__ == "__main__":
    print(f"\n{CYAN}{BOLD}{'='*50}")
    print(f"   💸 GenZ Tax Bot — Auto Launcher")
    print(f"{'='*50}{RESET}\n")

    check_dependencies()
    check_ollama()
    check_model()
    check_vector_db()
    launch_app()