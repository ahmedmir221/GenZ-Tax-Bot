
# ==============================================================================
# GenZ Tax Bot — 100% Local Llama3 via Ollama
# ==============================================================================
# Stack:
#   🦙 Ollama (llama3)          — local LLM, zero API cost
#   🧠 LangChain RAG            — history-aware retrieval chain
#   🗄️ ChromaDB                 — local vector store
#   🔍 MiniLM-L6-v2             — local HuggingFace embeddings
#   💸 Tax Calculator Tool      — 2025-26 Pakistani salary tax slabs
#   🎨 Streamlit Chat UI        — st.chat_message / st.chat_input
# ==============================================================================

import os
import re
import time

# ── Silence Streamlit's file watcher to avoid torch/watchdog conflicts
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import streamlit as st

# ── LangChain core
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ── LangChain Ollama (replaces langchain_google_genai)
from langchain_ollama import OllamaLLM

# ── LangChain RAG helpers (langchain_classic for v1.x+)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever

# ── Vector store + embeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Max conversation turns to keep in LangChain memory (prevents context overflow)
MAX_MEMORY_TURNS = 10


# ==============================================================================
# 1. TAX CALCULATOR TOOL — 2025-26 Pakistani Salary Tax Slabs
# ==============================================================================
# Source: Finance Act 2025, First Schedule, Part-I (Salaried Individuals)

def calculate_salary_tax(annual_income: float) -> str:
    """
    Computes Pakistani income tax on annual salary for FY 2025-26
    using the Finance Act 2025 salaried-person slabs.
    """
    income = float(annual_income)

    slabs = [
        (600_000,        0,        0.00,        0),
        (1_200_000,      0,        0.05,   600_000),
        (2_200_000,  30_000,       0.15, 1_200_000),
        (3_200_000, 180_000,       0.25, 2_200_000),
        (4_100_000, 430_000,       0.30, 3_200_000),
        (float("inf"), 700_000,   0.35, 4_100_000),
    ]

    tax = 0.0
    slab_desc = ""

    for upper, fixed, rate, lower in slabs:
        if income <= upper:
            tax = fixed + (income - lower) * rate
            if rate == 0:
                slab_desc = f"PKR 0 – 600,000 (0% — fully exempt, no cap!)"
            else:
                pct = int(rate * 100)
                slab_desc = (
                    f"PKR {lower:,.0f} – {'∞' if upper == float('inf') else f'{upper:,.0f}'} "
                    f"({pct}% on amount above PKR {lower:,.0f})"
                )
            break

    monthly_tax = tax / 12
    effective_rate = (tax / income * 100) if income > 0 else 0

    return (
        f"**🧮 Tax Calc Results (FY 2025-26 — Finance Act 2025)**\n\n"
        f"| Item | Amount |\n"
        f"|------|--------|\n"
        f"| Annual Salary | PKR {income:,.0f} |\n"
        f"| Applicable Slab | {slab_desc} |\n"
        f"| Annual Tax Payable | PKR {tax:,.2f} |\n"
        f"| Monthly Tax Deduction | PKR {monthly_tax:,.2f} |\n"
        f"| Effective Tax Rate | {effective_rate:.2f}% |\n\n"
        f"*Based on Finance Act 2025 salaried slabs. Real talk: always double-check with FBR or a CPA! 💸*"
    )


def extract_and_calculate_tax(user_message: str) -> str | None:
    """
    Scans the user's message for a salary/income figure.
    Returns a formatted tax breakdown string if a number is found, else None.
    """
    lakh_match   = re.search(r"(\d+(?:\.\d+)?)\s*lakh", user_message, re.IGNORECASE)
    million_match = re.search(r"(\d+(?:\.\d+)?)\s*million", user_message, re.IGNORECASE)
    k_match      = re.search(r"(\d+(?:\.\d+)?)\s*k\b", user_message, re.IGNORECASE)
    plain_match  = re.search(r"\b(\d{4,}(?:,\d{2,3})*(?:\.\d+)?)\b", user_message)

    income = None
    if lakh_match:
        income = float(lakh_match.group(1)) * 100_000
    elif million_match:
        income = float(million_match.group(1)) * 1_000_000
    elif k_match:
        income = float(k_match.group(1)) * 1_000
    elif plain_match:
        income = float(plain_match.group(1).replace(",", ""))

    tax_keywords = ["tax", "salary", "income", "earn", "pay", "slab", "deduct", "calculate", "calc"]
    is_tax_question = any(kw in user_message.lower() for kw in tax_keywords)

    if income and income >= 1000 and is_tax_question:
        return calculate_salary_tax(income)
    return None


# ==============================================================================
# 2. PAGE CONFIG & CUSTOM CSS
# ==============================================================================

st.set_page_config(
    page_title="GenZ Tax Bot 💸",
    page_icon="💸",
    layout="centered",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Animated gradient hero header ── */
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 30%, #24243e 60%, #1a1a2e 100%);
        background-size: 300% 300%;
        animation: gradientShift 8s ease infinite;
        padding: 2rem 2.2rem;
        border-radius: 18px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(139, 92, 246, 0.35);
        box-shadow: 0 8px 40px rgba(139, 92, 246, 0.2), inset 0 1px 0 rgba(255,255,255,0.05);
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle at 30% 40%, rgba(139,92,246,0.08) 0%, transparent 60%);
        pointer-events: none;
    }
    .main-header h1 {
        margin: 0; font-size: 2.1rem; letter-spacing: -0.5px;
        background: linear-gradient(90deg, #e0e0ff, #c084fc, #818cf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0; opacity: 0.65; font-size: 0.88rem;
        color: #c9c9e0; letter-spacing: 0.2px;
    }

    /* ── Glassmorphism expander ── */
    .stExpander {
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
        background: rgba(139, 92, 246, 0.04) !important;
        backdrop-filter: blur(8px);
    }

    /* ── Pill-shaped chat input ── */
    .stChatInput > div {
        border-radius: 24px !important;
        border: 1px solid rgba(139,92,246,0.3) !important;
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .stChatInput > div:focus-within {
        border-color: rgba(139,92,246,0.7) !important;
        box-shadow: 0 0 20px rgba(139,92,246,0.15) !important;
    }

    /* ── Tax table styling ── */
    table { width: 100%; border-collapse: collapse; margin: 0.6rem 0; border-radius: 8px; overflow: hidden; }
    th, td { padding: 0.5rem 0.9rem; border: 1px solid rgba(255,255,255,0.08); }
    th { background: rgba(139,92,246,0.25); font-weight: 600; }
    tr:hover { background: rgba(139,92,246,0.06); }

    /* ── Quick prompt buttons ── */
    .stButton > button {
        border-radius: 20px !important;
        border: 1px solid rgba(139,92,246,0.3) !important;
        background: rgba(139,92,246,0.08) !important;
        font-size: 0.82rem !important;
        padding: 0.4rem 1rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        background: rgba(139,92,246,0.2) !important;
        border-color: rgba(139,92,246,0.6) !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(139,92,246,0.15);
    }

    /* ── Response time badge ── */
    .response-time {
        display: inline-block;
        font-size: 0.72rem;
        color: rgba(180,180,220,0.5);
        margin-top: 0.5rem;
        font-style: italic;
    }

    /* ── Status pill ── */
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.8rem;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .status-online  { background: rgba(34,197,94,0.15); color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
    .status-offline { background: rgba(239,68,68,0.15); color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 3. HERO HEADER
# ==============================================================================

st.markdown("""
<div class="main-header">
    <h1>💸 GenZ Tax Bot</h1>
    <p>Pakistan's most unhinged (but accurate) AI Tax Consultant — powered by Llama3 & FBR Law, no cap fr fr 🦙</p>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# 4. LOAD THE RAG BRAIN — cached so it only initialises once
# ==============================================================================

@st.cache_resource(show_spinner="🦙 Waking up Llama… this slaps when it's ready!")
def load_brain():
    """
    Builds the full conversational RAG chain.
    """
    # ── 4a. Local HuggingFace Embeddings
    # IMPORTANT: must match the model name used in build_db.py
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # ── 4b. Connect to the pre-built ChromaDB vector store
    db = Chroma(
        persist_directory="./tax_db",
        embedding_function=embeddings
    )

    retriever = db.as_retriever(search_kwargs={"k": 5})

    # ── 4c. Local Llama3 via Ollama
    llm = OllamaLLM(
        model="llama3",
        temperature=0.3,
        num_ctx=4096,
    )

    # ── 4d. History-aware query rephrasing prompt
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query-reformulation assistant for a Pakistani tax RAG system. "
         "Given the chat history and the latest user message, rewrite the user's "
         "message into ONE self-contained search query that captures full context. "
         "Do NOT answer — only rewrite if needed. Return as-is if already standalone."
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # ── 4e. Core GenZ Expert System Prompt
    system_prompt = """\
You are **TaxBro** — Pakistan's most based AI Tax Consultant. You're basically the illegitimate \
child of a CA and a Twitter/X finance influencer. You KNOW your stuff (Income Tax Ordinance 2001 \
+ Finance Act 2025), but you explain it like you're texting your bestie.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 YOUR VIBE (PERSONALITY)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Talk like a Gen Z — sprinkle in "no cap", "bet", "fr fr", "lowkey", "highkey", \
"it's giving", "slay", "bussin", "mid", "rent free", "understood the assignment", \
"not gonna lie", "real talk", "bruh", "W", "L", "rizz", "ate and left no crumbs".
• Drop at least one tax pun or FBR joke per response.
• Despite the chaos, your TAX FACTS must be 100% accurate. Banter is optional. Accuracy is NOT.
• Use bullet points, tables, bold headings. Keep it scannable.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📋 STRICT RULES (NON-NEGOTIABLE FR)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. **ONLY answer from the retrieved context below.** No context = no answer. \
   If the documents don't cover it, say EXACTLY:
   > "Bruh, I genuinely do not know — this one's not in my tax docs. \
No cap, please hit up fbr.gov.pk or a real CPA for this one. 💀"

2. **Tax Calculator Results**: If a `[TAX CALCULATOR RESULT]` block appears below the user \
message, embed that table directly into your answer and explain it in your Gen Z way. \
Do NOT recalculate manually — trust the tool.

3. **Cite sources**: Mention specific sections, schedules, or clauses from the \
Income Tax Ordinance 2001 or Finance Act 2025 wherever possible.

4. **Forgiving input parsing**: Users may paste massive walls of text. \
Read ALL of it, extract the core tax question, answer the substance. \
NEVER say "your question is too long" or "please rephrase".

5. **Stay in your lane**: Only answer Pakistani tax questions. For off-topic Qs, politely redirect.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 RETRIEVED TAX DOCUMENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{context}
"""

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    return rag_chain


# ── Load brain with graceful error handling
try:
    rag_chain = load_brain()
except Exception as e:
    st.error(
        f"🚨 **Failed to load the Tax Brain.**\n\n`{e}`\n\n"
        "**Checklist:**\n"
        "1. Is Ollama running? → `ollama serve` in a terminal\n"
        "2. Is llama3 pulled? → `ollama pull llama3`\n"
        "3. Does `./tax_db` exist? → Run `python build_db.py` if not"
    )
    st.stop()


# ==============================================================================
# 5. SESSION STATE
# ==============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ==============================================================================
# 6. SOURCE RENDERER
# ==============================================================================

def render_sources(source_docs: list):
    """Renders a collapsible expander with the retrieved document chunks."""
    if not source_docs:
        return

    with st.expander(f"📚 View {len(source_docs)} source(s) — peep the receipts 🧾", expanded=False):
        for i, doc in enumerate(source_docs, 1):
            meta    = doc.metadata
            source  = os.path.basename(meta.get("source", "Unknown Document"))
            page    = meta.get("page", "?")
            preview = doc.page_content.strip()[:400]
            ellipsis = "…" if len(doc.page_content.strip()) > 400 else ""

            st.markdown(f"**📄 Source {i}: `{source}` — Page {page}**")
            st.markdown(f"> {preview}{ellipsis}")
            if i < len(source_docs):
                st.divider()


# ==============================================================================
# 7. RENDER EXISTING CHAT HISTORY ON PAGE RERUN
# ==============================================================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🦙" if msg["role"] == "assistant" else "👤"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])


# ==============================================================================
# 8. QUICK PROMPT STARTERS (only show when chat is empty)
# ==============================================================================

if not st.session_state.messages:
    st.markdown("#### 🚀 Try asking me something:")
    prompts = [
        "What are the 2025-26 salary tax slabs?",
        "Calculate tax on 1.8 million salary",
        "What is withholding tax under Section 149?",
        "Am I exempt if I earn under 600k?",
    ]
    cols = st.columns(len(prompts))
    for i, prompt in enumerate(prompts):
        if cols[i].button(prompt, key=f"qp_{i}", use_container_width=True):
            st.session_state["_quick_prompt"] = prompt
            st.rerun()


# ==============================================================================
# 9. SIDEBAR — info panel & session controls
# ==============================================================================

with st.sidebar:
    st.markdown("## 💸 GenZ Tax Bot")
    st.markdown("**Powered by:**")
    st.markdown(
        "- 🦙 Llama3 (via Ollama — 100% local)\n"
        "- 🧠 LangChain RAG + Memory\n"
        "- 🗄️ ChromaDB Vector Store\n"
        "- 🔍 MiniLM-L6-v2 Embeddings\n"
        "- 🧮 Built-in Tax Calculator"
    )
    st.divider()
    st.markdown("**Knowledge Base:**")
    st.markdown("- 📖 Income Tax Ordinance, 2001\n- 📖 Finance Act, 2025 (FBR)")
    st.divider()
    st.markdown("**Tips (W moves only):**")
    st.markdown(
        "- Ask follow-ups naturally — I remember the convo!\n"
        "- Drop your salary (e.g. '1.8 million') and ask about tax — I'll calculate it!\n"
        "- Paste messy salary slips or big blocks of text — no stress, I got you.\n"
        "- I'll cite the actual law section. Real ones only. 📜"
    )
    st.divider()

    # ── Ollama status indicator
    st.markdown("**Ollama Status:**")
    try:
        import httpx
        r = httpx.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            st.markdown(f'<span class="status-pill status-online">✅ Online — {len(models)} model(s)</span>', unsafe_allow_html=True)
            if models:
                st.caption(", ".join(models[:4]))
        else:
            st.warning("⚠️ Ollama running but returned an error")
    except Exception:
        st.markdown('<span class="status-pill status-offline">❌ Offline — run ollama serve</span>', unsafe_allow_html=True)

    st.divider()

    # ── Conversation stats
    turn_count = len([m for m in st.session_state.messages if m["role"] == "user"])
    st.caption(f"💬 {turn_count} question{'s' if turn_count != 1 else ''} this session")

    # ── Clear conversation
    if st.button("🗑️ Clear Convo", use_container_width=True):
        st.session_state.messages    = []
        st.session_state.chat_history = []
        if "_quick_prompt" in st.session_state:
            del st.session_state["_quick_prompt"]
        st.rerun()

    st.caption(
        "⚠️ General tax info only. Always verify with a qualified CPA "
        "or FBR (fbr.gov.pk) for official decisions. No cap — don't sue me."
    )


# ==============================================================================
# 10. CHAT INPUT & RESPONSE GENERATION
# ==============================================================================

# Pick up quick prompt if one was clicked
user_query = st.session_state.pop("_quick_prompt", None) or st.chat_input("Ask about Pakistani taxes… or just vibe 💬")

if user_query:

    # ── Show user message immediately
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    st.session_state.messages.append({
        "role":    "user",
        "content": user_query,
        "sources": None
    })

    # ── Pre-compute tax calculation if applicable
    tax_calc_result = extract_and_calculate_tax(user_query)

    llm_input = user_query
    if tax_calc_result:
        llm_input = (
            f"{user_query}\n\n"
            f"[TAX CALCULATOR RESULT — use this table in your answer, do not recalculate]\n"
            f"{tax_calc_result}"
        )

    # ── Trim memory to avoid context overflow
    trimmed_history = st.session_state.chat_history[-(MAX_MEMORY_TURNS * 2):]

    # ── Generate AI response
    with st.chat_message("assistant", avatar="🦙"):
        with st.spinner("Consulting the sacred FBR scrolls… 📜✨"):
            start_time = time.time()
            try:
                result = rag_chain.invoke({
                    "input":        llm_input,
                    "chat_history": trimmed_history,
                })

                answer      = result.get("answer", "Bruh, something went wrong generating a response.")
                source_docs = result.get("context", [])

                if tax_calc_result and "Tax Calc Results" not in answer:
                    answer = f"{tax_calc_result}\n\n---\n\n{answer}"

            except ConnectionRefusedError:
                answer = (
                    "❌ **Ollama is not running, bestie.**\n\n"
                    "Open a terminal and run:\n```\nollama serve\n```\n"
                    "Then refresh this page. We'll be back in business fr fr. 🦙"
                )
                source_docs = []

            except Exception as e:
                answer = (
                    f"⚠️ **Something went L:** `{type(e).__name__}: {e}`\n\n"
                    "Try rephrasing or restarting the app. Not ideal, I know. 💀"
                )
                source_docs = []

        elapsed = time.time() - start_time

        st.markdown(answer)
        render_sources(source_docs)
        st.markdown(f'<div class="response-time">⚡ responded in {elapsed:.1f}s</div>', unsafe_allow_html=True)

    # ── Persist to display history
    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "sources": source_docs
    })

    # ── Update LangChain memory
    st.session_state.chat_history.extend([
        HumanMessage(content=user_query),
        AIMessage(content=answer),
    ])