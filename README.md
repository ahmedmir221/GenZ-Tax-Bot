<div align="center">

# TaxBro 
**Pakistan's most based AI Tax Consultant — Hardened Guardrails Edition**

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain)](https://langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-White?style=for-the-badge&logo=ollama&logoColor=black)](https://ollama.ai/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-FF6B6B?style=for-the-badge)](https://trychroma.com/)

</div>

---

## 🌟 Overview

**TaxBro** is a localized, RAG-powered Gen Z tax assistant specifically designed for Pakistani taxation (FY 2025-26). It acts as a Gen Z Chartered Accountant who explains FBR (Federal Board of Revenue) laws with Gen Z slang but strictly adheres to airtight, correct facts. 

Built on a robust stack featuring **FastAPI**, **LangChain (LCEL)**, **ChromaDB**, and a local **Llama 3** model running through **Ollama**, TaxBro provides privacy-focused, offline-capable conversational tax consultancy.

## ✨ Features

- 🧠 **Local LLM Powered**: Uses Ollama with Llama 3 for 100% local, privacy-preserving inference. No data is sent to OpenAI or third-party APIs.
- 📚 **Retrieval-Augmented Generation (RAG)**: Ingests your official FBR PDF documents and uses history-aware retrieval to ground every answer in actual tax law.
- 🛡️ **Hardened System Guardrails**:
  - **Progressive Math Lock**: Prevents the LLM from hallucinating flat tax rates. Defers complex math to the built-in deterministic calculator.
  - **Provincial Sales Tax Law Lock**: Prevents conflating federal and provincial sales tax laws.
  - **Jargon Ban**: Strictly bans US/UK tax jargon (e.g., 401k, IRS, W-2) and forces local terminology (FBR, NTN, CNIC).
- 🧮 **Built-in Progressive Tax Calculator**: An independent, deterministic API endpoint that calculates Pakistani income tax using FY 2025-26 progressive slabs.
- 🔄 **Auto-Sync Engine**: A background worker automatically watches the `./Official Documents` folder for new PDFs and incrementally embeds them into the ChromaDB vector store without downtime.
- 💅 **Gen Z Frontend**: A dark-mode, neon-accented vanilla HTML/JS frontend that feels modern, responsive, and engaging.

## 🏗️ Architecture Stack

- **Backend Framework**: FastAPI
- **LLM Orchestration**: LangChain (LCEL 1.x)
- **Local Model Serving**: Ollama (llama3)
- **Vector Database**: ChromaDB
- **Embeddings**: HuggingFace (`all-MiniLM-L6-v2`)
- **Document Loading**: PyPDFLoader, RecursiveCharacterTextSplitter

## 🚀 Getting Started

### Prerequisites

1. **Python 3.9+**
2. **Ollama**: You need to install [Ollama](https://ollama.com/) to run the local LLM.

### 1. Model Setup

Ensure Ollama is running and download the Llama 3 model:

```bash
ollama serve
ollama pull llama3
```

### 2. Installation

Clone the repository and set up a virtual environment:

```bash
git clone https://github.com/your-username/taxbro.git
cd taxbro

# Create and activate virtual environment
python -m venv tax-env
# On Windows:
tax-env\Scripts\activate
# On Mac/Linux:
source tax-env/bin/activate

# Install dependencies
pip install fastapi uvicorn pydantic httpx langchain-core langchain-ollama langchain-community chromadb pypdf sentence-transformers
```

### 3. Add Knowledge Base

Create a folder named `Official Documents` in the root directory and place your tax law PDFs (e.g., Income Tax Ordinance, Finance Act 2025) inside it.

```bash
mkdir "Official Documents"
# (Copy your PDFs into this folder)
```

### 4. Run the Application

Start the FastAPI server. The vector database will automatically build on the first run.

```bash
uvicorn main:app --reload --port 8000
```

Visit `http://localhost:8000` in your browser to start chatting with TaxBro!

## 📁 Directory Structure

```text
.
├── main.py                 # FastAPI backend, RAG pipelines, and logic
├── index.html              # Frontend user interface
├── build_db.py             # Standalone DB builder (legacy/utility)
├── Official Documents/     # Put your FBR / tax PDFs here
├── tax_db/                 # Auto-generated ChromaDB storage
├── images/                 # Static assets and images
└── .gitignore              # Ignored files
```

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request if you'd like to improve the guardrails, add more tax calculators (e.g., Capital Gains, Property Tax), or enhance the frontend.

## 👤 Author

**Ahmed Mir**  
*Computer Engineering Graduate (GIKI) | Machine Learning & Cloud Enthusiast*  
[LinkedIn Profile](https://www.linkedin.com/in/ahmed-mir-247325139)

## 📝 License

This project is licensed under the MIT License.

---
*Disclaimer: TaxBro is an AI assistant meant for educational and informational purposes. Always verify complex tax scenarios with a certified tax professional or the official FBR website.*
