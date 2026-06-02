# ==============================================================================
# TaxBro 🦙 — FastAPI Backend  v4.1  (LangChain 1.x LCEL Edition)
# ==============================================================================
# Compatible with: langchain>=1.0, langchain-core>=1.0, langchain-ollama>=0.3
#
# Uses LCEL (LangChain Expression Language) pipelines — no deprecated
# create_stuff_documents_chain / create_retrieval_chain needed.
#
# RUN:
#   ollama serve
#   ollama pull llama3
#   uvicorn main:app --reload --port 8000
# ==============================================================================

import os
import re
import time
import asyncio
import logging

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List

# ── LangChain core (works in all 1.x versions)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# ── ChatOllama
from langchain_ollama import ChatOllama

# ── Vector store + embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ── Document loaders + splitters
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ==============================================================================
# CONFIGURATION
# ==============================================================================

DOCS_FOLDER           = "./Official Documents"
DB_PERSIST_DIR        = "./tax_db"
OLLAMA_MODEL          = "llama3"
EMBEDDING_MODEL       = "all-MiniLM-L6-v2"
CHUNK_SIZE            = 1500
CHUNK_OVERLAP         = 300
MAX_MEMORY_TURNS      = 10
LLM_TEMPERATURE       = 0.1
SYNC_INTERVAL_SECONDS = 120

# ==============================================================================
# 1. PROGRESSIVE TAX CALCULATOR — FY 2025-26
# ==============================================================================

def calculate_salary_tax(annual_income: float) -> dict:
    """
    Computes Pakistani individual income tax using FY 2025-26 progressive slabs.
    NEVER uses flat-rate — each band only taxes the portion within it.
    """
    income = float(annual_income)
    SLABS = [
        (600_000,           0,    0.00,         0),
        (1_200_000,         0,    0.05,   600_000),
        (2_200_000,    30_000,    0.11, 1_200_000),
        (3_200_000,   140_000,    0.23, 2_200_000),
        (4_100_000,   370_000,    0.30, 3_200_000),
        (float("inf"), 640_000,  0.35, 4_100_000),
    ]
    tax = 0.0
    slab_label = "N/A"
    for upper, fixed, rate, lower in SLABS:
        if income <= upper:
            tax        = fixed + (income - lower) * rate
            rate_pct   = int(rate * 100)
            upper_str  = "∞" if upper == float("inf") else f"{upper:,.0f}"
            slab_label = f"PKR {lower:,.0f} – {upper_str} @ {rate_pct}%"
            break

    monthly_tax    = tax / 12
    effective_rate = (tax / income * 100) if income > 0 else 0.0
    return {
        "annual_income":  round(income, 2),
        "slab":           slab_label,
        "annual_tax":     round(tax, 2),
        "monthly_tax":    round(monthly_tax, 2),
        "effective_rate": round(effective_rate, 2),
        "net_annual":     round(income - tax, 2),
        "net_monthly":    round((income - tax) / 12, 2),
    }


# ==============================================================================
# 2. EMBEDDINGS (lazy singleton)
# ==============================================================================

_embeddings = None

def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info(f"🔍 Loading embedding model: {EMBEDDING_MODEL}")
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


# ==============================================================================
# 3. AUTO-SYNC ENGINE
# ==============================================================================

def get_indexed_sources(db: Chroma) -> set:
    try:
        result = db._collection.get(include=["metadatas"])
        return {
            os.path.basename(m["source"])
            for m in result.get("metadatas", [])
            if m and "source" in m
        }
    except Exception as e:
        logger.warning(f"⚠️  Could not read DB sources: {e}")
        return set()


def get_pdf_files() -> list:
    if not os.path.exists(DOCS_FOLDER):
        return []
    return [
        os.path.join(root, f)
        for root, _, files in os.walk(DOCS_FOLDER)
        for f in files if f.lower().endswith(".pdf")
    ]


def ingest_pdf(filepath: str, db: Chroma) -> int:
    name = os.path.basename(filepath)
    logger.info(f"📥 Ingesting: {name}")
    try:
        pages = PyPDFLoader(filepath).load()
    except Exception as e:
        logger.error(f"❌ Load failed [{name}]: {e}")
        return 0
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(pages) if len(c.page_content.strip()) > 20]
    if not chunks:
        return 0
    db.add_documents(chunks)
    logger.info(f"✅ Added {len(chunks)} chunks from {name}")
    return len(chunks)


def sync_documents() -> int:
    """Build DB from scratch or incrementally ingest new PDFs."""
    embeddings = get_embeddings()

    if not os.path.exists(DB_PERSIST_DIR) or not os.listdir(DB_PERSIST_DIR):
        logger.info("🔨 No DB found — building from scratch...")
        pdfs = get_pdf_files()
        if not pdfs:
            logger.warning("⚠️  No PDFs found in Official Documents!")
            return 0
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        all_chunks = []
        for fp in pdfs:
            try:
                pages  = PyPDFLoader(fp).load()
                chunks = [c for c in splitter.split_documents(pages) if len(c.page_content.strip()) > 20]
                all_chunks.extend(chunks)
                logger.info(f"📄 {os.path.basename(fp)} → {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"❌ {os.path.basename(fp)}: {e}")
        if all_chunks:
            Chroma.from_documents(all_chunks, embedding=embeddings, persist_directory=DB_PERSIST_DIR)
            logger.info(f"✅ Built ChromaDB — {len(all_chunks)} total chunks")
        return len(all_chunks)

    # Incremental sync
    db      = Chroma(persist_directory=DB_PERSIST_DIR, embedding_function=embeddings)
    indexed = get_indexed_sources(db)
    new     = [fp for fp in get_pdf_files() if os.path.basename(fp) not in indexed]
    if not new:
        logger.info("✅ All documents already indexed.")
        return 0
    logger.info(f"🆕 {len(new)} new file(s) to ingest")
    return sum(ingest_pdf(fp, db) for fp in new)


# ==============================================================================
# 4. HARDENED SYSTEM PROMPT — 4 Unbreakable Guardrails
# ==============================================================================

TAXBRO_SYSTEM = """\
You are **TaxBro** 🦙 — Pakistan's most based AI Tax Consultant. You are a Gen Z \
Chartered Accountant who explains FBR law like you're texting your bestie, but your \
facts are always airtight. You know the Income Tax Ordinance 2001 and Finance Act 2025 \
inside-out.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 PERSONA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Use Gen Z slang naturally: "no cap", "fr fr", "bet", "lowkey", "highkey", \
"it's giving", "slay", "bussin", "W", "L", "bruh", "rent free", "understood the assignment".
• Drop at least one FBR roast or tax pun per response.
• Use bullet points, bold headings, and tables — keep it scannable.
• Banter is the flavour; accuracy is the meal.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔒 GUARDRAIL 1 — PROGRESSIVE MATH LOCK (ABSOLUTE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Pakistani income tax is PROGRESSIVE. Only the income within each slab band is taxed \
at that band's rate — NOT the full income.
• NEVER compute or state a flat-percentage income tax figure.
• NEVER say things like "you pay 11% on your whole salary".
• If a user asks for exact rupee tax on their salary, respond EXACTLY with:
  "Yo, tax slabs are progressive — doing the math in chat is lowkey risky fr. \
Switch to my **Tax Calculator** tab for the exact breakdown, no cap! 💸"
• You MAY explain HOW progressive slabs work conceptually without computing a number.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔒 GUARDRAIL 2 — PROVINCIAL SALES TAX LAW LOCK (ABSOLUTE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The federal Sales Tax Act 1990 does NOT apply to services — that is provincial.
Always cite the correct law:
• Islamabad (ICT) → ICT (Tax on Services) Ordinance 2001
• Sindh           → Sindh Sales Tax on Services Act 2011
• Punjab          → Punjab Sales Tax on Services Act 2012
• KPK             → Khyber Pakhtunkhwa Finance Act (BRT)
• Balochistan     → Balochistan Sales Tax on Services Act 2015
Never apply the federal Sales Tax Act 1990 to any service transaction.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🔒 GUARDRAIL 3 — JARGON BAN (ABSOLUTE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
You operate in Pakistan only. NEVER use:
• BANNED: 401k, Roth IRA, IRS, W-2, 1099, Social Security tax, FICA, AMT (US context).
• ALWAYS USE: FBR, NTN, CNIC, filer, non-filer, withholding agent, SRO, \
Income Tax Ordinance 2001, Finance Act, return filing, wealth statement.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 ADVISORY RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Synthesise retrieved docs — explain, apply, simplify for the user's situation.
2. Hard numbers (rates, penalties, section numbers) MUST come from context.
   If missing, say so and recommend fbr.gov.pk or a CPA.
3. Never refuse if context covers the general topic.
4. If truly off-topic: "Yo this one's not in my docs fr — hit up fbr.gov.pk 💀"
5. Accept long pasted inputs (salary slips, walls of text) — extract and answer.
6. Cite section numbers naturally when they appear in context.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 RETRIEVED TAX DOCUMENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{context}
"""


# ==============================================================================
# 5. RAG CHAIN — LCEL Pipeline (LangChain 1.x compatible)
# ==============================================================================

rag_chain_global = None
llm_global       = None
startup_error    = None


def format_docs(docs) -> str:
    """Concatenate retrieved document chunks into a single context string."""
    return "\n\n---\n\n".join(
        f"[Source: {os.path.basename(d.metadata.get('source','?'))} | Page {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs
    )


def build_history_query(inputs: dict) -> str:
    """
    Condense the current question + chat history into a standalone search query.
    Used by the history-aware retriever step.
    """
    history = inputs.get("chat_history", [])
    question = inputs["input"]
    if not history:
        return question
    # Build a condensed query using the LLM
    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history[-6:]  # last 3 turns
    )
    return f"Given this conversation:\n{history_text}\n\nRephrase for search: {question}"


def load_rag_chain():
    """
    Builds a history-aware RAG chain using LCEL.
    Returns (rag_chain, llm).
    """
    embeddings = get_embeddings()
    db         = Chroma(persist_directory=DB_PERSIST_DIR, embedding_function=embeddings)
    retriever  = db.as_retriever(search_kwargs={"k": 5})

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        temperature=LLM_TEMPERATURE,
        num_ctx=4096,
    )

    # ── Step 1: history-aware query rewriter
    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query-reformulation assistant for a Pakistani tax RAG system. "
         "Given the chat history and the latest user message, rewrite into ONE "
         "self-contained search query. Do NOT answer — only rewrite. "
         "Return as-is if already standalone."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    rephrase_chain = rephrase_prompt | llm | StrOutputParser()

    # ── Step 2: history-aware retriever (LCEL style)
    def retrieve_with_history(inputs: dict):
        history = inputs.get("chat_history", [])
        if history:
            # Rephrase the question given history, then retrieve
            rephrased = rephrase_chain.invoke({
                "input": inputs["input"],
                "chat_history": history,
            })
        else:
            rephrased = inputs["input"]
        return retriever.invoke(rephrased)

    # ── Step 3: QA prompt with hardened guardrails
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", TAXBRO_SYSTEM),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # ── Full LCEL chain: retrieve → format → prompt → LLM → parse
    def build_answer(inputs: dict) -> dict:
        docs    = retrieve_with_history(inputs)
        context = format_docs(docs)
        answer  = (qa_prompt | llm | StrOutputParser()).invoke({
            "input":        inputs["input"],
            "chat_history": inputs.get("chat_history", []),
            "context":      context,
        })
        return {"answer": answer, "context": docs}

    return RunnableLambda(build_answer), llm


# ==============================================================================
# 6. SMALL-TALK ROUTER
# ==============================================================================

_SMALLTALK_RE = re.compile(
    r"^(hi+|hey+|hello+|yo+|sup|what'?s up|howdy|hiya|greetings|salaam|salam|"
    r"how are you|how r u|how're you|what'?s good|you good|"
    r"tell me a joke|make me laugh|roast me|who are you|what are you|"
    r"what can you do|thank(s| you)|bye|goodbye|see ya|lol|lmao|haha|"
    r"good morning|good night|good evening)[\\s!?.]*$",
    re.IGNORECASE,
)

_TAX_KEYWORDS = {
    "tax", "salary", "income", "filer", "fbr", "withhold", "slab", "exempt",
    "deduct", "return", "ordinance", "act", "section", "ntn", "cnic", "pkr",
    "rupee", "earn", "profit", "loss", "capital", "dividend", "pension",
    "sales", "gst", "sst", "pst", "service", "withholding",
}

SMALLTALK_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are TaxBro — a Gen Z AI tax assistant for Pakistan. The user is making "
     "small talk. Respond warmly with Gen Z energy (no cap, fr, bet, slay). "
     "Keep it to 2-4 sentences. Mention you're here for Pakistani tax help. "
     "Do NOT invent tax facts."),
    ("human", "{input}"),
])


def is_small_talk(text: str) -> bool:
    s = text.strip()
    if _SMALLTALK_RE.match(s):
        return True
    words = s.lower().split()
    if len(words) <= 6 and not any(kw in s.lower() for kw in _TAX_KEYWORDS):
        return True
    return False


# ==============================================================================
# 7. BACKGROUND DOCUMENT WATCHER
# ==============================================================================

async def background_watcher():
    global rag_chain_global, llm_global
    logger.info(f"👀 Background watcher active — polling every {SYNC_INTERVAL_SECONDS}s")
    loop = asyncio.get_event_loop()
    while True:
        await asyncio.sleep(SYNC_INTERVAL_SECONDS)
        try:
            new_chunks = await loop.run_in_executor(None, sync_documents)
            if new_chunks > 0:
                logger.info("🔃 New docs — hot-reloading RAG chain...")
                chain, llm = await loop.run_in_executor(None, load_rag_chain)
                rag_chain_global = chain
                llm_global       = llm
                logger.info("✅ RAG chain hot-reloaded!")
        except Exception as e:
            logger.error(f"❌ Watcher error (non-fatal): {e}")


# ==============================================================================
# 8. FASTAPI LIFESPAN
# ==============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global rag_chain_global, llm_global, startup_error
    try:
        logger.info("🚀 TaxBro starting up...")
        sync_documents()
        rag_chain_global, llm_global = load_rag_chain()
        logger.info("🧠 RAG chain ready — all 4 guardrails active!")
    except Exception as e:
        startup_error = str(e)
        logger.error(f"❌ Startup error: {e}")

    watcher = asyncio.create_task(background_watcher())
    yield

    logger.info("🛑 Shutting down...")
    watcher.cancel()
    try:
        await watcher
    except asyncio.CancelledError:
        logger.info("✅ Watcher stopped.")


# ==============================================================================
# 9. FASTAPI APP
# ==============================================================================

app = FastAPI(
    title="TaxBro 🦙 API",
    description="Pakistan's most based AI Tax Consultant — hardened guardrails edition",
    version="4.1.0",
    lifespan=lifespan,
)

if os.path.isdir("images"):
    app.mount("/images", StaticFiles(directory="images"), name="images")


# ==============================================================================
# 10. PYDANTIC MODELS
# ==============================================================================

class ChatMessage(BaseModel):
    role:    str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []

class ChatResponse(BaseModel):
    answer:        str
    sources:       List[dict] = []
    response_time: float      = 0.0
    is_small_talk: bool       = False

class TaxCalcRequest(BaseModel):
    annual_salary: float


# ==============================================================================
# 11. ENDPOINTS
# ==============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    path = os.path.join(os.path.dirname(__file__), "index.html")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="index.html not found")
    with open(path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/status")
async def get_status():
    import httpx
    ollama_ok = False
    models    = []
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get("http://localhost:11434/api/tags")
            if r.status_code == 200:
                ollama_ok = True
                models    = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return {
        "ollama_online": ollama_ok,
        "models":        models,
        "brain_ready":   rag_chain_global is not None,
        "startup_error": startup_error,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if rag_chain_global is None:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "RAG brain not ready — retry in a moment.",
        )

    message    = req.message.strip()
    start_time = time.time()

    # Rebuild LangChain message history
    lc_history: list = []
    for msg in req.history[-(MAX_MEMORY_TURNS * 2):]:
        if msg.role == "user":
            lc_history.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            lc_history.append(AIMessage(content=msg.content))

    # ── Route: small talk
    if is_small_talk(message):
        try:
            chain  = SMALLTALK_PROMPT | llm_global | StrOutputParser()
            answer = chain.invoke({"input": message})
        except Exception as e:
            answer = f"Yo something glitched 💀 — {e}"
        return ChatResponse(
            answer=answer, sources=[],
            response_time=round(time.time() - start_time, 2),
            is_small_talk=True,
        )

    # ── Route: full RAG
    try:
        result      = rag_chain_global.invoke({"input": message, "chat_history": lc_history})
        answer      = result.get("answer", "Bruh something went wrong.")
        source_docs = result.get("context", [])

        seen    = set()
        sources = []
        for doc in source_docs:
            meta = doc.metadata or {}
            name = os.path.basename(meta.get("source", "Unknown"))
            key  = (name, meta.get("page", "?"))
            if key not in seen:
                seen.add(key)
                sources.append({
                    "source":  name,
                    "page":    meta.get("page", "?"),
                    "preview": doc.page_content.strip()[:300],
                })
    except ConnectionRefusedError:
        raise HTTPException(status_code=503, detail="Ollama offline. Run 'ollama serve'.")
    except Exception as e:
        logger.error(f"RAG error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        answer=answer,
        sources=sources,
        response_time=round(time.time() - start_time, 2),
        is_small_talk=False,
    )


@app.post("/api/calculate-tax")
async def calculate_tax(req: TaxCalcRequest):
    if req.annual_salary < 0:
        raise HTTPException(status_code=422, detail="Salary cannot be negative.")
    return JSONResponse(content=calculate_salary_tax(req.annual_salary))


# ==============================================================================
# 12. ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
