# ==============================================================================
# GenZ Tax Bot — Vector Database Builder (Optimised Chunking)
# ==============================================================================
# This script loads ALL documents from the 'Official Documents' folder using
# LangChain's DirectoryLoader with glob **/*.* to catch every PDF, TXT, MD, etc.
#
# Chunking Strategy (balanced for advisory quality):
#   chunk_size=1500    — large enough to preserve full paragraphs/sections
#   chunk_overlap=300  — generous overlap so the LLM never misses context
#                        that spans chunk boundaries
#
# HOW TO RUN:
#   python build_db.py
# ==============================================================================

import os
import shutil

# ── Document loaders
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import DirectoryLoader

# ── Text splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Embeddings & vector store
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ── Configuration
DOCS_FOLDER    = "./Official Documents"
DB_PERSIST_DIR = "./tax_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Optimal chunking parameters — larger chunks = more context for the LLM
CHUNK_SIZE    = 1500
CHUNK_OVERLAP = 300

print("=" * 60)
print("  GenZ Tax Bot — Building the Brain (Offline Mode)")
print("=" * 60)

# ── Step 0: Wipe old database for a clean rebuild
if os.path.exists(DB_PERSIST_DIR):
    print("\n🧹 Wiping the old tax_db folder for a clean rebuild...")
    shutil.rmtree(DB_PERSIST_DIR)

# ── Step 1: Load EVERY document from 'Official Documents'
print("\n📂 Step 1: Loading documents from '{}'...".format(DOCS_FOLDER))

if not os.path.exists(DOCS_FOLDER):
    print("❌ ERROR: '{}' folder not found!".format(DOCS_FOLDER))
    print("   Create the folder and add your PDF/TXT/MD files, then re-run.")
    exit(1)

# DirectoryLoader with glob **/*.* picks up ALL file types recursively
# silent_errors=True skips unreadable files gracefully instead of crashing
loader = DirectoryLoader(
       './Official Documents',
       glob="**/*.pdf",
       loader_cls=PyPDFLoader
   )
documents = loader.load()

if not documents:
    print("❌ ERROR: No documents found in '{}'!".format(DOCS_FOLDER))
    print("   Add PDF, TXT, or MD files and re-run.")
    exit(1)

print("✅ Loaded {} raw document pages/sections.".format(len(documents)))

# ── Step 2: Chunk documents with optimal parameters
print("\n✂️  Step 2: Splitting into chunks (size={}, overlap={})...".format(
    CHUNK_SIZE, CHUNK_OVERLAP
))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],  # prefer splitting at natural boundaries
)
raw_chunks = text_splitter.split_documents(documents)

# Filter out tiny chunks that are just whitespace or headers
chunks = [c for c in raw_chunks if len(c.page_content.strip()) > 20]
print("✅ Created {} valid chunks (filtered out {} tiny fragments).".format(
    len(chunks), len(raw_chunks) - len(chunks)
))

# ── Step 3: Generate embeddings using local HuggingFace model
print("\n🔍 Step 3: Loading local embedding model '{}'...".format(EMBEDDING_MODEL))
print("   (First run downloads ~80MB model — subsequent runs are instant)")

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# ── Step 4: Build and persist ChromaDB vector store
print("\n🗄️  Step 4: Building ChromaDB vector store...")
print("   Processing {} chunks — no rate limits, let your machine cook! 🔥".format(len(chunks)))

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PERSIST_DIR,
)

print("\n" + "=" * 60)
print("  ✅ MASSIVE W! Vector database built successfully!")
print("  📊 {} chunks indexed in '{}'".format(len(chunks), DB_PERSIST_DIR))
print("  🚀 You can now run: python main.py")
print("=" * 60)