<div align="center">

# TaxBro 🦙
**Pakistan's most based AI Tax Consultant — Hardened Guardrails Edition**

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain)](https://langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-White?style=for-the-badge&logo=ollama&logoColor=black)](https://ollama.ai/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B6B?style=for-the-badge)](https://trychroma.com/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)

</div>

---

## 🌟 Overview

**TaxBro** is a localized, RAG-powered Gen Z tax assistant built specifically for Pakistani taxation (FY 2025-26). It acts as a Gen Z Chartered Accountant who explains FBR (Federal Board of Revenue) laws in plain language but with airtight, hallucination-resistant accuracy.

Built on **FastAPI**, **LangChain (LCEL)**, **ChromaDB**, and a local **Llama 3** model via **Ollama** — fully offline, zero API costs, zero data leaks.

## ✨ Features

- 🧠 **100% Local LLM**: Ollama + Llama 3 — no OpenAI, no cloud, your data stays on your machine.
- 📚 **RAG Knowledge Base**: Ingests official FBR PDFs and uses history-aware retrieval to ground every answer in real law.
- 🛡️ **4 Hardened Guardrails**:
  - **Progressive Math Lock** — prevents flat-rate tax hallucinations, defers to the built-in calculator.
  - **Provincial Sales Tax Lock** — correctly distinguishes federal vs. provincial service taxes.
  - **Jargon Ban** — bans US/UK tax terms (401k, IRS, W-2), enforces FBR/NTN/CNIC vocabulary.
  - **Small-Talk Router** — routes off-topic messages to a lightweight response, saving LLM context.
- 🧮 **Progressive Tax Calculator**: Deterministic FY 2025-26 slab engine — no LLM involved, always correct.
- 🔄 **Auto-Sync Engine**: Background worker polls `./Official Documents/` every 2 min and incrementally embeds new PDFs without downtime.
- 💅 **Custom Frontend**: Dark-mode, neon-accented vanilla HTML/JS UI served directly by FastAPI.

## 🏗️ Architecture

| Layer | Technology |
|---|---|
| Backend API | FastAPI + Uvicorn |
| LLM Orchestration | LangChain LCEL (v1.x) |
| Local Model Serving | Ollama (llama3) |
| Vector Store | ChromaDB |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| PDF Parsing | PyPDFLoader + RecursiveCharacterTextSplitter |
| Frontend | Vanilla HTML/JS (TailwindCSS CDN) |

## 🚀 How to Run

### Prerequisites

- **Python 3.9+**
- **Ollama** — install from [ollama.com](https://ollama.com/download)
- **Git**

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/ahmedmir221/GenZ-Tax-Bot.git
cd GenZ-Tax-Bot
```

---

### Step 2 — Create & Activate Virtual Environment

```bash
# Create virtual environment
python -m venv tax-env

# Activate — Windows
tax-env\Scripts\activate

# Activate — macOS / Linux
source tax-env/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Start Ollama & Pull the Model

Open a **separate terminal** and run:

```bash
# Start the Ollama daemon
ollama serve

# Pull Llama 3 (one-time, ~4.7 GB download)
ollama pull llama3
```

> Keep this terminal running in the background. TaxBro talks to Ollama on `http://localhost:11434`.

---

### Step 5 — Add Your Tax Law PDFs

Place your FBR/tax law PDFs (e.g., Income Tax Ordinance 2001, Finance Act 2025) into the `Official Documents/` folder:

```
GenZ-Tax-Bot/
└── Official Documents/
    ├── IncomeTaxOrdinance2001.pdf
    ├── FinanceAct2025.pdf
    └── ... (any other FBR PDFs)
```

> The vector database (`tax_db/`) is built **automatically on first startup**. No manual step needed.

---

### Step 6 — Run the App

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open your browser and go to:

```
http://localhost:8000
```

> 💡 **For development with auto-reload:**
> ```bash
> uvicorn main:app --reload --port 8000
> ```

---

### Step 7 — Verify the Engine is Ready

In the top-right of the UI you will see a status badge:

| Badge | Meaning |
|---|---|
| ⏳ System Checking... | App just started, polling Ollama |
| ⏳ Parsing Vector Store... | Ollama is up, RAG chain loading |
| ✅ TaxBro Engine Ready | Fully operational — start chatting! |
| ❌ Ollama Connection Failed | Run `ollama serve` in a terminal |

---

## 📁 Project Structure

```
GenZ-Tax-Bot/
├── main.py                # FastAPI backend — RAG chain, API endpoints, auto-sync
├── index.html             # Frontend UI served by FastAPI
├── build_db.py            # Standalone utility to manually rebuild the vector DB
├── requirements.txt       # Python dependencies
├── Official Documents/    # 📂 Put your FBR PDFs here (git-ignored)
│   └── README.md          # Placeholder — explains what goes here
├── tax_db/                # 🔒 Auto-generated ChromaDB store (git-ignored)
├── images/                # Static assets
└── .gitignore
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the frontend (`index.html`) |
| `GET` | `/api/status` | Health check — Ollama + brain status |
| `POST` | `/api/chat` | Send a message, get a RAG-powered response |
| `POST` | `/api/calculate-tax` | Deterministic tax calculation (no LLM) |

### Example — Tax Calculation API

```bash
curl -X POST http://localhost:8000/api/calculate-tax \
  -H "Content-Type: application/json" \
  -d '{"annual_salary": 1800000}'
```

```json
{
  "annual_income": 1800000.0,
  "slab": "PKR 1,200,000 – 2,200,000 @ 11%",
  "annual_tax": 96000.0,
  "monthly_tax": 8000.0,
  "effective_rate": 5.33,
  "net_annual": 1704000.0,
  "net_monthly": 142000.0
}
```

## 🤝 Contributing

Contributions are welcome! Open an issue or submit a PR to improve guardrails, add more calculators (Capital Gains, Property Tax), or enhance the UI.

## 👤 Author

**Ahmed Mir**  
*Computer Engineering Graduate | ML & Cloud Enthusiast*  
[LinkedIn](https://www.linkedin.com/in/ahmed-mir-247325139) · [GitHub](https://github.com/ahmedmir221)

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

*⚠️ Disclaimer: TaxBro is an AI assistant for educational and informational purposes only. Always verify tax scenarios with a certified tax professional or [fbr.gov.pk](https://fbr.gov.pk).*
