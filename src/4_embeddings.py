"""
=============================================================================
4. EMBEDDINGS — Converting Text to Vectors for Semantic Search
=============================================================================

PURPOSE:
    Learn how embeddings work — the CORE technology behind RAG search.
    Embeddings convert text into numerical vectors (arrays of floats) that
    capture the MEANING of text. Similar meanings → similar vectors.

WHY THIS MATTERS FOR OUR MEDICAL RAG AGENT:
    When a patient asks "I have a terrible headache", the system needs to
    find documents about "head pain", "migraine", "cephalalgia" — even
    though none of those words match "headache" exactly. Keyword search
    fails here. Embeddings solve this by comparing MEANING, not words.

WHAT YOU'LL LEARN:
    1. What embeddings are and how they capture semantic meaning
    2. How to create embeddings with LangChain
    3. How cosine similarity measures "closeness" of meaning
    4. 5 different embedding providers and when to use each
    5. Hands-on medical similarity demos

=============================================================================
"""

import sys
from pathlib import Path
import numpy as np

# =============================================================================
# PATH SETUP — So we can import from config.py in the same directory
# =============================================================================
# sys.path.insert(0, ...) adds our src/ folder to Python's module search path.
# This lets us do "from config import embeddings" even when running the script
# from a different working directory (e.g., the project root).
#
# Path(__file__).resolve().parent = absolute path to the folder containing THIS file
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import embeddings


# =============================================================================
# SECTION 1: WHAT ARE EMBEDDINGS?
# =============================================================================
#
# An embedding is a VECTOR (a list of numbers) that represents the MEANING
# of a piece of text. Think of it as converting human language into a format
# that math can work with.
#
# SIMPLE ANALOGY — GPS Coordinates for Meaning:
# ┌─────────────────────────────────────────────────────────────────────┐
# │  Just like GPS coordinates place cities on a 2D map:               │
# │                                                                     │
# │     City          Latitude   Longitude                              │
# │     ─────────     ────────   ─────────                              │
# │     New York      40.71      -74.01                                 │
# │     Boston        42.36      -71.06     ← close to NY (nearby)     │
# │     Tokyo         35.68      139.69     ← far from NY (distant)    │
# │                                                                     │
# │  Embeddings place WORDS/SENTENCES in a high-dimensional "map":     │
# │                                                                     │
# │     Text            Vector (simplified to 3D)                       │
# │     ───────────     ─────────────────────────                       │
# │     "headache"      [0.82, -0.15, 0.44, ...]                       │
# │     "head pain"     [0.80, -0.13, 0.46, ...]  ← close (similar!)  │
# │     "diabetes"      [-0.31, 0.72, 0.11, ...]  ← far (different!)  │
# │                                                                     │
# │  Close vectors = similar meaning. Far vectors = different meaning.  │
# └─────────────────────────────────────────────────────────────────────┘
#
# BUT instead of 2 dimensions (lat/long), embeddings use HUNDREDS:
#   - Our model (all-MiniLM-L6-v2) uses 384 dimensions
#   - OpenAI's text-embedding-3-large uses up to 3072 dimensions
#   - More dimensions = more nuance captured, but more memory/slower
#
# HOW DO MODELS LEARN THESE VECTORS?
#   The embedding model is a neural network trained on BILLIONS of text pairs.
#   During training, it learns that:
#     - "headache" and "head pain" appear in similar contexts → similar vectors
#     - "headache" and "diabetes" appear in different contexts → different vectors
#     - "heart attack" and "myocardial infarction" mean the same → very close vectors
#
# VECTOR DIMENSIONS — Why 384?
# ┌─────────────────────────────────────────────────────────────────────┐
# │  Each dimension captures some aspect of meaning (not human-readable)│
# │                                                                     │
# │  Imagine (grossly simplified):                                      │
# │    Dim 0:  How "medical" is this text?        (0.0 = not, 1.0 = very)│
# │    Dim 1:  How "emotional" is this text?      (0.0 = not, 1.0 = very)│
# │    Dim 2:  How "body-related" is this text?   (0.0 = not, 1.0 = very)│
# │    ...                                                               │
# │    Dim 383: Some other learned feature                               │
# │                                                                     │
# │  In reality, dimensions aren't this clean — they're learned features│
# │  that blend many concepts together. But more dims = finer detail.   │
# └─────────────────────────────────────────────────────────────────────┘
#
# =============================================================================


# =============================================================================
# SECTION 2: EMBEDDING PROVIDERS — 5 Options Compared
# =============================================================================
#
# There are MANY ways to create embeddings. Here are the 5 most common
# providers in LangChain, with code examples for each.
#
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 1: HuggingFaceEmbeddings ← CHOSEN (free, local, no API key!)
# ─────────────────────────────────────────────────────────────────────────────
#   WHY WE CHOSE THIS:
#     - Completely FREE — no API key, no usage limits, no billing
#     - Runs LOCALLY — your data never leaves your machine (privacy!)
#     - Good quality — all-MiniLM-L6-v2 is battle-tested, widely used
#     - Small model — ~90MB download, loads in ~2 seconds after first run
#
#   CODE (this is what our config.py uses):
#     from langchain_huggingface import HuggingFaceEmbeddings
#
#     embeddings = HuggingFaceEmbeddings(
#         model_name="all-MiniLM-L6-v2",     # 384 dimensions, ~90MB
#         model_kwargs={"device": "cpu"},      # or "cuda" for GPU
#         encode_kwargs={"normalize_embeddings": True},  # L2 normalize
#     )
#
#   INSTALL: pip install langchain-huggingface sentence-transformers
#
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 2: OpenAIEmbeddings (highest quality, paid)
# ─────────────────────────────────────────────────────────────────────────────
#   WHEN TO USE: Production apps where quality matters more than cost.
#   OpenAI's embeddings consistently top leaderboards for English text.
#
#   CODE:
#     from langchain_openai import OpenAIEmbeddings
#
#     embeddings = OpenAIEmbeddings(
#         model="text-embedding-3-small",   # 1536 dims, $0.02/1M tokens
#         # model="text-embedding-3-large", # 3072 dims, $0.13/1M tokens
#         api_key="sk-your-key-here",       # or set OPENAI_API_KEY env var
#     )
#
#   PRICING: ~$0.02 per 1 million tokens for the small model.
#     For 10,000 medical documents ≈ $0.01 (very cheap).
#
#   INSTALL: pip install langchain-openai
#
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 3: CohereEmbeddings (good free tier)
# ─────────────────────────────────────────────────────────────────────────────
#   WHEN TO USE: Want cloud-hosted quality embeddings but can't pay much.
#   Cohere offers a generous free tier: 1,000 calls/month for free.
#
#   CODE:
#     from langchain_cohere import CohereEmbeddings
#
#     embeddings = CohereEmbeddings(
#         model="embed-english-v3.0",       # 1024 dims
#         cohere_api_key="your-key-here",   # or set COHERE_API_KEY env var
#     )
#
#   FREE TIER: 1,000 API calls/month (each call can batch multiple texts).
#     Enough for development and small projects.
#
#   INSTALL: pip install langchain-cohere
#
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 4: OllamaEmbeddings (fully local, needs Ollama server)
# ─────────────────────────────────────────────────────────────────────────────
#   WHEN TO USE: Want local embeddings AND local LLM. Ollama runs both.
#   Great for fully offline setups or when you need complete data privacy.
#
#   CODE:
#     from langchain_ollama import OllamaEmbeddings
#
#     embeddings = OllamaEmbeddings(
#         model="nomic-embed-text",  # 768 dims, ~275MB
#         # model="mxbai-embed-large",  # 1024 dims, ~670MB (better quality)
#         base_url="http://localhost:11434",  # Ollama server URL
#     )
#
#   SETUP: Install Ollama (https://ollama.com), then:
#     ollama pull nomic-embed-text   # Download the embedding model
#     ollama serve                   # Start the server (usually auto-starts)
#
#   INSTALL: pip install langchain-ollama
#
# ─────────────────────────────────────────────────────────────────────────────
# OPTION 5: GoogleGenerativeAIEmbeddings (free tier available)
# ─────────────────────────────────────────────────────────────────────────────
#   WHEN TO USE: Already using Google Cloud / Gemini. Free tier is generous.
#
#   CODE:
#     from langchain_google_genai import GoogleGenerativeAIEmbeddings
#
#     embeddings = GoogleGenerativeAIEmbeddings(
#         model="models/embedding-001",      # 768 dims
#         google_api_key="your-key-here",    # or set GOOGLE_API_KEY env var
#     )
#
#   FREE TIER: 1,500 requests/day (plenty for development).
#
#   INSTALL: pip install langchain-google-genai
#
# ─────────────────────────────────────────────────────────────────────────────
#
# COMPARISON TABLE:
# ┌──────────────────────────┬───────┬──────────┬─────────────┬───────────────┐
# │ Provider                 │ Cost  │ Quality  │ Privacy     │ Setup         │
# ├──────────────────────────┼───────┼──────────┼─────────────┼───────────────┤
# │ HuggingFace (local)      │ Free  │ Good     │ Full (local)│ pip install   │
# │ OpenAI                   │ Paid  │ Highest  │ Cloud       │ API key       │
# │ Cohere                   │ Free* │ High     │ Cloud       │ API key       │
# │ Ollama (local)           │ Free  │ Good     │ Full (local)│ Install app   │
# │ Google GenAI             │ Free* │ High     │ Cloud       │ API key       │
# └──────────────────────────┴───────┴──────────┴─────────────┴───────────────┘
# * Free tier with limits
#
# FOR THIS PROJECT: HuggingFace is perfect. Zero cost, zero setup hassle,
# and good enough quality for a medical RAG learning project.
#
# =============================================================================


# =============================================================================
# SECTION 3: CREATING EMBEDDINGS — embed_query() vs embed_documents()
# =============================================================================
#
# LangChain embedding models have TWO main methods:
#
#   embed_query(text: str) → list[float]
#       Embeds a SINGLE piece of text. Used for the user's QUESTION.
#       Returns one vector (a list of 384 floats for our model).
#
#   embed_documents(texts: list[str]) → list[list[float]]
#       Embeds MULTIPLE texts at once. Used for your DOCUMENTS/knowledge base.
#       Returns a list of vectors (one per input text).
#       More efficient than calling embed_query() in a loop because
#       the model processes them in batches internally.
#
# WHY TWO METHODS?
#   Some providers (like Cohere) use different internal processing for
#   queries vs documents (called "input_type"). For most models like
#   HuggingFace, both methods produce the same vectors — but it's good
#   practice to use the right one for clarity and future-proofing.
#
# FLOW IN RAG:
# ┌─────────────────────────────────────────────────────────────────────┐
# │                                                                     │
# │  INDEXING (one-time setup):                                        │
# │    documents = ["Headache is a pain in the head region...",        │
# │                 "Diabetes is a metabolic disorder...", ...]         │
# │    doc_vectors = embeddings.embed_documents(documents)             │
# │    → Store vectors in a vector database (ChromaDB, FAISS, etc.)    │
# │                                                                     │
# │  QUERYING (every user question):                                   │
# │    query = "What causes head pain?"                                │
# │    query_vector = embeddings.embed_query(query)                    │
# │    → Find closest doc_vectors using cosine similarity              │
# │    → Return the matching documents as context for the LLM          │
# │                                                                     │
# └─────────────────────────────────────────────────────────────────────┘
#
# =============================================================================


def create_embedding_demo():
    """
    Demonstrate how to create embeddings for single queries and multiple documents.
    Shows the structure and dimensions of embedding vectors.
    """
    print("=" * 70)
    print("  DEMO 1: Creating Embeddings")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # embed_query() — Embed a single text (typically the user's question)
    # -------------------------------------------------------------------------
    # Returns: list[float] — a single vector of 384 floating-point numbers
    # Each float is typically between -1.0 and 1.0 (when normalized)
    # -------------------------------------------------------------------------

    query = "What are the symptoms of a headache?"
    query_vector = embeddings.embed_query(query)

    print(f"\n--- embed_query() ---")
    print(f"  Input text: \"{query}\"")
    print(f"  Output type: {type(query_vector).__name__} of {type(query_vector[0]).__name__}")
    print(f"  Vector dimension: {len(query_vector)}")
    print(f"  First 10 values: {[round(v, 4) for v in query_vector[:10]]}")
    print(f"  Value range: [{min(query_vector):.4f}, {max(query_vector):.4f}]")

    # -------------------------------------------------------------------------
    # embed_documents() — Embed multiple texts at once (your knowledge base)
    # -------------------------------------------------------------------------
    # Returns: list[list[float]] — a list of vectors, one per document
    # BATCH PROCESSING: This is faster than calling embed_query() N times
    #   because the model processes multiple texts in parallel internally.
    # -------------------------------------------------------------------------

    documents = [
        "Headache is characterized by pain in the head or upper neck region.",
        "Diabetes mellitus is a group of metabolic diseases involving high blood sugar.",
        "Hypertension, or high blood pressure, increases the risk of heart disease.",
    ]
    doc_vectors = embeddings.embed_documents(documents)

    print(f"\n--- embed_documents() ---")
    print(f"  Number of documents: {len(documents)}")
    print(f"  Number of vectors returned: {len(doc_vectors)}")
    print(f"  Each vector dimension: {len(doc_vectors[0])}")
    for i, doc in enumerate(documents):
        # Show a truncated preview of each document and its vector
        preview = doc[:50] + "..." if len(doc) > 50 else doc
        print(f"  Doc {i}: \"{preview}\"")
        print(f"         → [{doc_vectors[i][0]:.4f}, {doc_vectors[i][1]:.4f}, "
              f"{doc_vectors[i][2]:.4f}, ... ] ({len(doc_vectors[i])} dims)")

    return query_vector, doc_vectors


# =============================================================================
# SECTION 4: COSINE SIMILARITY — Measuring Semantic Closeness
# =============================================================================
#
# Now that we have vectors, how do we measure if two texts are "similar"?
# The answer: COSINE SIMILARITY.
#
# WHAT IS COSINE SIMILARITY?
#   It measures the ANGLE between two vectors, ignoring their length.
#   Think of two arrows pointing from the origin — cosine similarity
#   tells you how much they point in the SAME DIRECTION.
#
#   Cosine Similarity Formula:
#     cos(A, B) = (A · B) / (||A|| × ||B||)
#
#   Where:
#     A · B     = dot product (sum of element-wise multiplication)
#     ||A||     = magnitude (L2 norm) of vector A
#     ||B||     = magnitude (L2 norm) of vector B
#
#   OUTPUT RANGE: -1.0 to 1.0 (for normalized vectors: 0.0 to 1.0)
#     1.0  = identical meaning (vectors point in same direction)
#     0.0  = completely unrelated (vectors are perpendicular)
#    -1.0  = opposite meaning (rare in practice)
#
# VISUAL (2D simplified):
# ┌──────────────────────────────────────────┐
# │           ↗ "head pain"                  │
# │         ↗  (angle ≈ 5°)                  │
# │       ↗    cos ≈ 0.99                    │
# │     →  "headache"                        │
# │                                          │
# │                                          │
# │              ↑ "diabetes"                │
# │              (angle ≈ 75°)               │
# │              cos ≈ 0.26                  │
# └──────────────────────────────────────────┘
#   Small angle = high similarity (headache ↔ head pain)
#   Large angle = low similarity  (headache ↔ diabetes)
#
# COSINE SIMILARITY vs EUCLIDEAN DISTANCE:
# ┌─────────────────────────────────────────────────────────────────────┐
# │                                                                     │
# │  Cosine Similarity:                                                │
# │    - Measures DIRECTION (angle between vectors)                    │
# │    - Ignores vector LENGTH (magnitude)                             │
# │    - "headache" and "Headache is a severe condition" get similar   │
# │       scores because they POINT the same way, despite different    │
# │       magnitudes from different text lengths.                      │
# │    - Range: -1 to 1 (higher = more similar)                       │
# │    - PREFERRED for text embeddings — text length shouldn't matter  │
# │                                                                     │
# │  Euclidean Distance:                                               │
# │    - Measures straight-line DISTANCE between vector endpoints      │
# │    - Affected by vector LENGTH (magnitude)                         │
# │    - A short document and a long document about the same topic     │
# │       might have large distance due to different magnitudes.       │
# │    - Range: 0 to infinity (lower = more similar)                   │
# │    - Better for cases where magnitude matters (e.g., intensity)    │
# │                                                                     │
# │  Formula comparison:                                               │
# │    Cosine:    cos(A, B) = (A · B) / (||A|| × ||B||)              │
# │    Euclidean: d(A, B)   = sqrt(sum((A_i - B_i)²))               │
# │                                                                     │
# │  WHY WE USE COSINE: In our config, we set                         │
# │    encode_kwargs={"normalize_embeddings": True}                    │
# │  This L2-normalizes all vectors to length 1.0, which means:       │
# │    - Cosine similarity = simple dot product (no division needed!)  │
# │    - Euclidean distance and cosine become equivalent               │
# │    - Faster computation, same results                              │
# │                                                                     │
# └─────────────────────────────────────────────────────────────────────┘
#
# =============================================================================


def cosine_similarity(vec_a, vec_b):
    """
    Calculate cosine similarity between two vectors using numpy.

    MANUAL IMPLEMENTATION (educational — libraries like sklearn have this built-in):

    Steps:
        1. Compute the dot product: A · B = sum(a_i * b_i)
        2. Compute the magnitudes: ||A|| = sqrt(sum(a_i²))
        3. Divide: cos(A, B) = (A · B) / (||A|| × ||B||)

    NOTE: Since our embeddings are already L2-normalized (norm = 1.0),
    the denominator is always 1.0 × 1.0 = 1.0, so cosine similarity
    simplifies to just the dot product. We keep the full formula here
    for educational purposes — it works correctly either way.

    Parameters:
        vec_a: First embedding vector (list or numpy array)
        vec_b: Second embedding vector (list or numpy array)

    Returns:
        float: Similarity score between -1.0 and 1.0
               (0.0 to 1.0 for normalized embeddings)
    """
    # Convert to numpy arrays for vectorized math (much faster than Python loops)
    a = np.array(vec_a)
    b = np.array(vec_b)

    # Step 1: Dot product — sum of element-wise multiplication
    # For 384-dim vectors: a[0]*b[0] + a[1]*b[1] + ... + a[383]*b[383]
    dot_product = np.dot(a, b)

    # Step 2: Magnitudes (L2 norms) — "length" of each vector
    # np.linalg.norm computes sqrt(sum(x_i²))
    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    # Step 3: Cosine similarity = dot product / (magnitude_a * magnitude_b)
    # Guard against division by zero (shouldn't happen with real embeddings)
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    similarity = dot_product / (magnitude_a * magnitude_b)

    return float(similarity)


def similarity_demo():
    """
    Demonstrate cosine similarity with medical terms.
    Shows that embeddings capture SEMANTIC meaning, not just word overlap.
    """
    print("\n" + "=" * 70)
    print("  DEMO 2: Cosine Similarity — Semantic Closeness")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Pair 1: "headache" vs "head pain" — Should be HIGH similarity
    # These mean essentially the same thing, but share only one word.
    # -------------------------------------------------------------------------

    text_a = "headache"
    text_b = "head pain"

    vec_a = embeddings.embed_query(text_a)
    vec_b = embeddings.embed_query(text_b)

    sim_high = cosine_similarity(vec_a, vec_b)

    print(f"\n  Pair 1 (similar meaning):")
    print(f"    \"{text_a}\" vs \"{text_b}\"")
    print(f"    Cosine Similarity: {sim_high:.4f}")
    print(f"    Interpretation: {'Very similar!' if sim_high > 0.7 else 'Somewhat similar' if sim_high > 0.4 else 'Not very similar'}")

    # -------------------------------------------------------------------------
    # Pair 2: "headache" vs "diabetes" — Should be LOW similarity
    # These are both medical terms, but completely different conditions.
    # -------------------------------------------------------------------------

    text_c = "diabetes"

    vec_c = embeddings.embed_query(text_c)

    sim_low = cosine_similarity(vec_a, vec_c)

    print(f"\n  Pair 2 (different meaning):")
    print(f"    \"{text_a}\" vs \"{text_c}\"")
    print(f"    Cosine Similarity: {sim_low:.4f}")
    print(f"    Interpretation: {'Very similar!' if sim_low > 0.7 else 'Somewhat similar' if sim_low > 0.4 else 'Not very similar'}")

    # -------------------------------------------------------------------------
    # The GAP between these two scores is what makes semantic search work!
    # RAG uses this to find the MOST relevant documents for a query.
    # -------------------------------------------------------------------------

    print(f"\n  ┌─────────────────────────────────────────────────────┐")
    print(f"  │  Similarity gap: {sim_high:.4f} vs {sim_low:.4f}             │")
    print(f"  │  Difference: {sim_high - sim_low:.4f}                            │")
    print(f"  │  This gap lets semantic search distinguish relevant  │")
    print(f"  │  documents from irrelevant ones!                     │")
    print(f"  └─────────────────────────────────────────────────────┘")

    return sim_high, sim_low


def medical_similarity_matrix():
    """
    Compare multiple medical terms against each other to show how
    embeddings capture medical semantic relationships.

    This shows the REAL power of embeddings: they understand that
    "chest pain" is more related to "heart attack" than to "knee pain",
    even though none of these phrases share any words!
    """
    print("\n" + "=" * 70)
    print("  DEMO 3: Medical Semantic Relationship Matrix")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # Medical terms with interesting semantic relationships:
    #   - "chest pain" and "heart attack" are medically related
    #     (chest pain is a common symptom of heart attack)
    #   - "chest pain" and "knee pain" both contain "pain" but are unrelated
    #   - "heart attack" and "knee pain" are completely different
    # -------------------------------------------------------------------------

    terms = [
        "chest pain",
        "heart attack",
        "knee pain",
    ]

    print(f"\n  Terms being compared:")
    for i, term in enumerate(terms):
        print(f"    {i + 1}. \"{term}\"")

    # Create embeddings for all terms at once (using embed_documents for batch)
    vectors = embeddings.embed_documents(terms)

    # -------------------------------------------------------------------------
    # Build a similarity matrix — compare every term with every other term
    # This is what vector databases do internally to find nearest neighbors
    # -------------------------------------------------------------------------

    print(f"\n  Similarity Matrix:")
    print(f"  {'':20s}", end="")
    for term in terms:
        print(f"  {term:>14s}", end="")
    print()
    print(f"  {'─' * 20}" + f"{'─' * 16}" * len(terms))

    for i, term_i in enumerate(terms):
        print(f"  {term_i:20s}", end="")
        for j, term_j in enumerate(terms):
            sim = cosine_similarity(vectors[i], vectors[j])
            # Highlight high similarity (above 0.5) vs low similarity
            marker = " *" if sim > 0.5 and i != j else "  "
            print(f"  {sim:>12.4f}{marker}", end="")
        print()

    print(f"\n  (* = notable similarity, diagonal = 1.0 = identical)")

    # -------------------------------------------------------------------------
    # Detailed pair-by-pair analysis with medical context
    # -------------------------------------------------------------------------

    print(f"\n  Pair Analysis:")

    # Chest pain vs Heart attack
    sim_chest_heart = cosine_similarity(vectors[0], vectors[1])
    print(f"\n    \"chest pain\" vs \"heart attack\":  {sim_chest_heart:.4f}")
    print(f"      Why? Chest pain is a PRIMARY symptom of heart attack.")
    print(f"      The model learned this from seeing them together in medical texts.")

    # Chest pain vs Knee pain
    sim_chest_knee = cosine_similarity(vectors[0], vectors[2])
    print(f"\n    \"chest pain\" vs \"knee pain\":     {sim_chest_knee:.4f}")
    print(f"      Why? Both contain \"pain\" but affect completely different body")
    print(f"      areas with different causes and treatments.")

    # Heart attack vs Knee pain
    sim_heart_knee = cosine_similarity(vectors[1], vectors[2])
    print(f"\n    \"heart attack\" vs \"knee pain\":    {sim_heart_knee:.4f}")
    print(f"      Why? Completely different conditions — cardiac vs orthopedic.")

    # -------------------------------------------------------------------------
    # Key insight: The ranking shows the model UNDERSTANDS medical relationships
    # -------------------------------------------------------------------------

    pairs = [
        ("chest pain ↔ heart attack", sim_chest_heart),
        ("chest pain ↔ knee pain", sim_chest_knee),
        ("heart attack ↔ knee pain", sim_heart_knee),
    ]
    pairs.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  Ranked by similarity (highest first):                  │")
    for rank, (label, score) in enumerate(pairs, 1):
        bar_len = int(score * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"  │    {rank}. {label:30s} {score:.4f} {bar} │")
    print(f"  │                                                         │")
    print(f"  │  The model correctly identifies that chest pain is more  │")
    print(f"  │  related to heart attack than to knee pain — EVEN       │")
    print(f"  │  THOUGH \"chest pain\" and \"knee pain\" share the word     │")
    print(f"  │  \"pain\"! This is the power of semantic embeddings.      │")
    print(f"  └─────────────────────────────────────────────────────────┘")


# =============================================================================
# SECTION 5: MAIN — Run All Demos
# =============================================================================
# Run this file directly to see embeddings in action:
#   python src/4_embeddings.py
# =============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("  EMBEDDINGS TUTORIAL — Text → Vectors → Semantic Search")
    print("  Model: HuggingFace all-MiniLM-L6-v2 (384 dimensions)")
    print("=" * 70)

    # ─────────────────────────────────────────────────────────────────────
    # Demo 1: Show how embeddings are created and what they look like
    # ─────────────────────────────────────────────────────────────────────
    query_vector, doc_vectors = create_embedding_demo()

    # ─────────────────────────────────────────────────────────────────────
    # Demo 2: Cosine similarity — "headache" vs "head pain" vs "diabetes"
    # ─────────────────────────────────────────────────────────────────────
    sim_high, sim_low = similarity_demo()

    # ─────────────────────────────────────────────────────────────────────
    # Demo 3: Medical relationship matrix — chest pain, heart attack, knee pain
    # ─────────────────────────────────────────────────────────────────────
    medical_similarity_matrix()

    # ─────────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────────

    print("\n" + "=" * 70)
    print("  KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. Embeddings convert text → vectors (arrays of numbers)
       Our model: 384 floats per text, capturing semantic meaning.

    2. Similar meanings → similar vectors → high cosine similarity
       "headache" ↔ "head pain" = high score
       "headache" ↔ "diabetes"  = low score

    3. Cosine similarity measures the ANGLE between vectors (direction),
       not the distance. This makes it robust to text length differences.

    4. This is the FOUNDATION of RAG: embed query → find similar docs
       → pass relevant docs to LLM → get accurate answer.

    5. We use HuggingFace (free, local). In production, consider
       OpenAI or Cohere for higher quality at a cost.

    Next: Run src/5_vectorstore.py to learn how to store and search
    these vectors efficiently using a vector database!
    """)
    print("=" * 70)
