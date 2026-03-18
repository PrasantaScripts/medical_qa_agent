"""
=============================================================================
CONFIG — Environment Setup, LLM Initialization, and Embedding Model
=============================================================================

PURPOSE:
    Central configuration file that initializes all shared components:
    - Loads environment variables (API keys) from .env
    - Creates the ChatGroq LLM instance
    - Creates the HuggingFaceEmbeddings instance
    - Defines paths used across the project

WHY A SEPARATE CONFIG?
    - Single source of truth for model configuration
    - Change model/settings in one place, affects entire project
    - Avoids repeating initialization code in every file
    - Environment variables stay secure (not hardcoded)

USAGE:
    from config import llm, embeddings, PATHS
    response = llm.invoke("Hello!")

=============================================================================
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# =============================================================================
# LOAD ENVIRONMENT VARIABLES
# =============================================================================
# python-dotenv reads your .env file and sets the variables in os.environ
# load_dotenv() looks for .env in the current directory and parent directories
#
# .env file format (key=value, one per line):
#   GROQ_API_KEY=gsk_your_key_here
#
# SECURITY: .env is in .gitignore — NEVER commit API keys to git!
# =============================================================================

load_dotenv()  # Loads .env from project root

# Verify API key exists — fail fast with helpful error
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError(
        "❌ GROQ_API_KEY not found!\n"
        "   1. Copy .env.example to .env\n"
        "   2. Get your free key at: https://console.groq.com/keys\n"
        "   3. Add it to .env: GROQ_API_KEY=gsk_your_key_here"
    )


# =============================================================================
# PROJECT PATHS
# =============================================================================
# Using pathlib.Path for cross-platform compatibility (Windows/Linux/Mac)
# All paths are relative to project root, so the project is portable
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATHS = {
    "project_root": PROJECT_ROOT,
    "raw_data": PROJECT_ROOT / "data" / "raw",
    "processed_data": PROJECT_ROOT / "data" / "processed",
    "knowledge_base": PROJECT_ROOT / "data" / "processed" / "medical_knowledge_base.json",
    "vectorstore": PROJECT_ROOT / "vectorstore",
}


# =============================================================================
# LLM INITIALIZATION — ChatGroq (Llama 3.3 70B)
# =============================================================================
# We use Groq because:
#   1. FREE tier: 30 requests/min, 14,400 requests/day
#   2. FAST: Groq runs models on custom LPU hardware (~500 tokens/sec)
#   3. Llama 3.3 70B: Open-source, very capable, supports tool calling
#
# AVAILABLE GROQ MODELS (as of 2025):
# ┌─────────────────────────────┬────────┬───────────┬─────────────────────────┐
# │ Model                       │ Params │ Context   │ Best For                │
# ├─────────────────────────────┼────────┼───────────┼─────────────────────────┤
# │ llama-3.3-70b-versatile     │ 70B    │ 128K      │ General + tool calling  │ ← CHOSEN
# │ llama-3.1-8b-instant        │ 8B     │ 128K      │ Fast, simple tasks      │
# │ gemma2-9b-it                │ 9B     │ 8K        │ Google's efficient model│
# │ mixtral-8x7b-32768          │ 47B*   │ 32K       │ Mixture of experts      │
# └─────────────────────────────┴────────┴───────────┴─────────────────────────┘
# * Mixtral uses 8 experts × 7B, but only 2 active at a time
#
# KEY PARAMETERS:
#   temperature (0.0 - 2.0):
#     - 0.0 = deterministic, always picks most likely token (good for factual Q&A)
#     - 0.7 = balanced creativity (good for general use)
#     - 1.0+ = more random/creative (good for brainstorming, bad for medical)
#     For medical Q&A, we use LOW temperature for accuracy.
#
#   max_tokens:
#     Maximum output length. Higher = more detailed answers but slower/costlier.
#     1024 tokens ≈ 750 words — good for detailed medical explanations.
#
# ALTERNATIVE LLM PROVIDERS (not used here):
#   - ChatOpenAI (OpenAI GPT-4) — highest quality, paid
#   - ChatAnthropic (Claude) — great reasoning, paid
#   - ChatOllama (local models) — free, no API, but slower
#   - ChatGoogleGenerativeAI (Gemini) — free tier available
#   - ChatCohere (Command R+) — good free tier
# =============================================================================

from langchain_groq import ChatGroq

# Read model name from env, with default fallback
MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0.3,       # Low for medical accuracy — factual, consistent answers
    max_tokens=1024,       # Enough for detailed medical explanations
    api_key=GROQ_API_KEY,  # Explicitly pass key (also reads GROQ_API_KEY env var)
    # -------------------------------------------------------------------------
    # Other useful parameters (uncomment to customize):
    # top_p=0.9,           # Nucleus sampling — alternative to temperature
    # stop=None,           # Stop sequences — stop generation at specific tokens
    # model_kwargs={},     # Additional model-specific parameters
    # streaming=True,      # Enable token-by-token streaming (set per call usually)
    # -------------------------------------------------------------------------
)


# =============================================================================
# EMBEDDINGS INITIALIZATION — HuggingFace all-MiniLM-L6-v2
# =============================================================================
# Embeddings convert text → vectors (arrays of numbers) that capture meaning.
# Similar texts → similar vectors. This is the core of semantic search.
#
# We use HuggingFaceEmbeddings because:
#   1. FREE: Runs locally, no API key needed
#   2. FAST: ~90MB model, loads once, processes quickly
#   3. GOOD QUALITY: all-MiniLM-L6-v2 is a proven general-purpose model
#
# AVAILABLE EMBEDDING MODELS:
# ┌──────────────────────────────────┬──────────┬────────────┬──────────────────┐
# │ Model                            │ Dim      │ Size       │ Notes            │
# ├──────────────────────────────────┼──────────┼────────────┼──────────────────┤
# │ all-MiniLM-L6-v2                 │ 384      │ ~90MB      │ Fast, good       │ ← CHOSEN
# │ all-mpnet-base-v2                │ 768      │ ~420MB     │ Better quality   │
# │ BAAI/bge-small-en-v1.5           │ 384      │ ~130MB     │ BGE series       │
# │ BAAI/bge-large-en-v1.5           │ 1024     │ ~1.3GB     │ Best open-source │
# │ nomic-ai/nomic-embed-text-v1.5   │ 768      │ ~550MB     │ Long context     │
# └──────────────────────────────────┴──────────┴────────────┴──────────────────┘
#
# DIMENSION (Dim): Length of the output vector. Higher = more information but
#   larger index size and slower search. 384 is a great sweet spot.
#
# ALTERNATIVE EMBEDDING PROVIDERS (not used here):
#   - OpenAIEmbeddings (text-embedding-3-small/large) — highest quality, paid
#   - CohereEmbeddings (embed-english-v3.0) — good free tier
#   - OllamaEmbeddings (nomic-embed-text) — fully local, needs Ollama running
#   - GoogleGenerativeAIEmbeddings (embedding-001) — free tier
#
# FIRST RUN: The model auto-downloads from HuggingFace (~90MB). Takes ~1 min.
# Subsequent runs: Loaded from cache (~2 seconds).
# Cache location: ~/.cache/huggingface/ (or TRANSFORMERS_CACHE env var)
# =============================================================================

from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME,
    # -------------------------------------------------------------------------
    # model_kwargs:
    #   device: "cpu" (default) or "cuda" (if you have a GPU)
    #   GPU makes embedding ~10x faster for large datasets
    # -------------------------------------------------------------------------
    model_kwargs={"device": "cpu"},
    # -------------------------------------------------------------------------
    # encode_kwargs:
    #   normalize_embeddings: L2 normalize vectors so cosine similarity works
    #   correctly with dot product (faster computation, same results)
    # -------------------------------------------------------------------------
    encode_kwargs={"normalize_embeddings": True},
)


# =============================================================================
# QUICK VERIFICATION — Run this file directly to test setup
# =============================================================================
# python src/config.py
# Should print: model info, a test LLM response, and embedding dimensions
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Configuration Verification")
    print("=" * 60)

    # Test 1: Check paths
    print(f"\n📁 Project root: {PROJECT_ROOT}")
    print(f"   Knowledge base: {PATHS['knowledge_base']}")
    print(f"   Knowledge base exists: {PATHS['knowledge_base'].exists()}")

    # Test 2: LLM
    print(f"\n🤖 LLM: {MODEL_NAME}")
    print("   Testing with a simple query...")
    response = llm.invoke("Say 'Config OK' in exactly 2 words.")
    print(f"   Response: {response.content}")

    # Test 3: Embeddings
    print(f"\n🔢 Embedding model: {EMBEDDING_MODEL_NAME}")
    test_embedding = embeddings.embed_query("test medical query")
    print(f"   Embedding dimension: {len(test_embedding)}")
    print(f"   First 5 values: {test_embedding[:5]}")

    print("\n✅ All configurations loaded successfully!")
    print("   Next: Run src/1_basic_chain.py to learn LCEL basics")
