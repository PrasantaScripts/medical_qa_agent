"""
=============================================================================
5. VECTOR STORES & RETRIEVERS — Indexing and Searching Document Embeddings
=============================================================================

PURPOSE:
    This file teaches you how to:
    1. Take chunked documents and store their embeddings in a vector database
    2. Search that database to find the most relevant chunks for a query
    3. Use different search strategies (similarity, MMR, threshold-based)

WHAT IS A VECTOR STORE?
    Think of it like a specialized database, but instead of searching by exact
    keywords (like SQL WHERE clause), it searches by MEANING.

    Traditional DB:  SELECT * FROM docs WHERE content LIKE '%diabetes%'
                     ^ only finds docs with the exact word "diabetes"

    Vector Store:    query = "high blood sugar condition"
                     ^ finds docs about diabetes, hyperglycemia, insulin resistance
                       even if they never say "high blood sugar"

    How? Because the embeddings (numeric vectors) for semantically similar text
    are close together in vector space. The vector store does fast nearest-neighbor
    search to find the closest matches.

THE RAG PIPELINE SO FAR:
    File 1: Basic chains (LCEL)
    File 2: Document loaders (get raw text)
    File 3: Text splitters (chunk into pieces)
    File 4: Embeddings (text -> vectors)
    File 5: Vector stores (store & search vectors) ← YOU ARE HERE
    File 6: RAG chain (combine retriever + LLM for Q&A)

WHAT THIS FILE DOES:
    - Loads our medical_knowledge_base.json documents
    - Splits them into chunks (RecursiveCharacterTextSplitter)
    - Creates a FAISS vector index from those chunks
    - Saves / loads the index to/from disk
    - Demonstrates different retrieval strategies
    - Compares similarity search vs MMR search

USAGE:
    # Run standalone to build index and test queries:
    python src/5_vector_store.py

    # Import in other files:
    from five_vector_store import build_vectorstore, load_vectorstore

=============================================================================
"""

import sys
import os
import json
from pathlib import Path

# =============================================================================
# PATH SETUP — So Python can find our config.py
# =============================================================================
# sys.path.insert(0, ...) adds the src/ directory to Python's module search path.
# This lets us do "from config import ..." even when running from project root.
# The 0 means "add to the front of the path" so it's checked first.
# =============================================================================

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import embeddings, PATHS


# =============================================================================
# IMPORTS — Vector Store, Text Splitter, Document Types
# =============================================================================
# langchain_community.vectorstores.FAISS:
#   LangChain's wrapper around Facebook's FAISS library.
#   FAISS = Facebook AI Similarity Search — a library for efficient
#   similarity search of dense vectors. Written in C++ with Python bindings.
#
# RecursiveCharacterTextSplitter:
#   Our text splitter from File 3. Splits on paragraphs -> sentences -> words
#   to keep semantically related text together.
#
# Document:
#   LangChain's standard document class with .page_content and .metadata
# =============================================================================

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# =============================================================================
# VECTOR STORE OPTIONS — 6 Popular Choices Compared
# =============================================================================
#
# There are MANY vector databases. Here are the 6 most popular ones used with
# LangChain, with code examples for each. We chose FAISS for this project.
#
# ┌────────────┬────────────────────┬───────────┬──────────────────────────────┐
# │ Store      │ Backend            │ Cost      │ Best For                     │
# ├────────────┼────────────────────┼───────────┼──────────────────────────────┤
# │ FAISS      │ In-memory / file   │ Free      │ Local dev, prototypes        │ ← CHOSEN
# │ Chroma     │ SQLite             │ Free      │ Prototyping, small apps      │
# │ Pinecone   │ Managed cloud      │ Freemium  │ Production, auto-scaling     │
# │ Weaviate   │ Self-hosted/cloud  │ Free/Paid │ Hybrid search, GraphQL       │
# │ Qdrant     │ Rust engine        │ Free/Paid │ High performance at scale    │
# │ pgvector   │ PostgreSQL ext     │ Free      │ Already using PostgreSQL     │
# └────────────┴────────────────────┴───────────┴──────────────────────────────┘
#
# -----------------------------------------------------------------------------
# 1. FAISS (Chosen) — Facebook AI Similarity Search
# -----------------------------------------------------------------------------
#   WHY WE CHOSE IT:
#     - No server needed — runs entirely in-process (just a Python library)
#     - Saves to a single folder with 2 files (index.faiss + index.pkl)
#     - Blazing fast — C++ core, supports GPU acceleration
#     - Perfect for learning & prototyping — zero infrastructure
#     - Used by Meta, Spotify, and many others at massive scale
#
#   LIMITATIONS:
#     - No built-in filtering (metadata filtering is done post-search)
#     - No multi-user access (single process)
#     - No auto-updates — must rebuild index to add/remove docs
#     - In-memory — index must fit in RAM
#
#   CODE EXAMPLE:
#     from langchain_community.vectorstores import FAISS
#     vectorstore = FAISS.from_documents(documents, embedding_model)
#     vectorstore.save_local("vectorstore/")          # Save to disk
#     vectorstore = FAISS.load_local("vectorstore/",  # Load from disk
#                                     embedding_model,
#                                     allow_dangerous_deserialization=True)
#
# -----------------------------------------------------------------------------
# 2. Chroma — SQLite-Backed Vector Store
# -----------------------------------------------------------------------------
#   PROS:
#     - SQLite backend = persistent by default (survives restarts)
#     - Great metadata filtering (SQL-like WHERE clauses)
#     - Built-in embedding function support
#     - Good documentation and active community
#
#   LIMITATIONS:
#     - Slower than FAISS for large datasets (>1M vectors)
#     - SQLite can have write contention with concurrent access
#
#   INSTALL: pip install langchain-chroma
#
#   CODE EXAMPLE:
#     from langchain_chroma import Chroma
#
#     # Creates a persistent SQLite database in ./chroma_db/
#     vectorstore = Chroma.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         persist_directory="./chroma_db",
#         collection_name="medical_docs"  # Like a table name
#     )
#
#     # Filter by metadata during search!
#     results = vectorstore.similarity_search(
#         "diabetes symptoms",
#         k=5,
#         filter={"category": "diagnosis"}  # Only search diagnosis docs
#     )
#
# -----------------------------------------------------------------------------
# 3. Pinecone — Managed Cloud Vector Database
# -----------------------------------------------------------------------------
#   PROS:
#     - Fully managed — no infrastructure to maintain
#     - Auto-scales from 0 to billions of vectors
#     - Built-in metadata filtering and namespaces
#     - 99.99% uptime SLA (paid plans)
#     - Free tier: 1 index, 100K vectors (enough for prototyping)
#
#   LIMITATIONS:
#     - Requires internet connection and API key
#     - Vendor lock-in (your data is in their cloud)
#     - Can get expensive at scale ($70/month+)
#
#   INSTALL: pip install langchain-pinecone pinecone-client
#
#   CODE EXAMPLE:
#     from pinecone import Pinecone, ServerlessSpec
#     from langchain_pinecone import PineconeVectorStore
#
#     # Initialize Pinecone client
#     pc = Pinecone(api_key="your-pinecone-api-key")
#
#     # Create an index (do this once)
#     pc.create_index(
#         name="medical-docs",
#         dimension=384,           # Must match your embedding model!
#         metric="cosine",         # cosine, euclidean, or dotproduct
#         spec=ServerlessSpec(cloud="aws", region="us-east-1")
#     )
#
#     # Create vectorstore from documents
#     vectorstore = PineconeVectorStore.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         index_name="medical-docs",
#         namespace="v1"           # Optional: organize by version
#     )
#
# -----------------------------------------------------------------------------
# 4. Weaviate — Hybrid Search with GraphQL API
# -----------------------------------------------------------------------------
#   PROS:
#     - Hybrid search: combines vector search + keyword search (BM25)
#       (vector finds semantic matches, BM25 finds exact keyword matches,
#        then merges results — best of both worlds!)
#     - GraphQL API — flexible querying with relationships
#     - Multi-tenancy support (multiple users, isolated data)
#     - Can auto-vectorize (has built-in embedding models)
#
#   LIMITATIONS:
#     - Heavier setup (Docker or cloud service)
#     - GraphQL learning curve
#     - More complex than simple vector stores
#
#   INSTALL: pip install langchain-weaviate weaviate-client
#
#   CODE EXAMPLE:
#     import weaviate
#     from langchain_weaviate import WeaviateVectorStore
#
#     # Connect to Weaviate (Docker: docker-compose up -d)
#     client = weaviate.connect_to_local()  # localhost:8080
#
#     vectorstore = WeaviateVectorStore.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         client=client,
#         index_name="MedicalDocs"  # Weaviate class name (PascalCase!)
#     )
#
#     # Hybrid search (alpha=0.5 means 50% vector + 50% keyword)
#     results = vectorstore.similarity_search(
#         "diabetes treatment",
#         k=5,
#         alpha=0.5  # 0 = pure keyword, 1 = pure vector
#     )
#
# -----------------------------------------------------------------------------
# 5. Qdrant — Rust-Based High-Performance Vector Database
# -----------------------------------------------------------------------------
#   PROS:
#     - Written in Rust — extremely fast and memory-efficient
#     - Advanced filtering (nested conditions, geo-filters, range queries)
#     - Payload (metadata) is a first-class citizen, not an afterthought
#     - Can run in-memory (like FAISS) OR as a server (like Pinecone)
#     - Free self-hosted, or managed cloud available
#
#   LIMITATIONS:
#     - Smaller community than FAISS or Pinecone
#     - Server mode requires Docker or binary install
#
#   INSTALL: pip install langchain-qdrant qdrant-client
#
#   CODE EXAMPLE:
#     from langchain_qdrant import QdrantVectorStore
#     from qdrant_client import QdrantClient
#
#     # Option A: In-memory (like FAISS, good for testing)
#     vectorstore = QdrantVectorStore.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         location=":memory:",       # In-memory mode
#         collection_name="medical"
#     )
#
#     # Option B: Persistent on disk
#     vectorstore = QdrantVectorStore.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         path="./qdrant_data",      # Local persistent storage
#         collection_name="medical"
#     )
#
#     # Option C: Connect to Qdrant server (Docker)
#     # docker run -p 6333:6333 qdrant/qdrant
#     client = QdrantClient(host="localhost", port=6333)
#     vectorstore = QdrantVectorStore(
#         client=client,
#         collection_name="medical",
#         embedding=embeddings
#     )
#
# -----------------------------------------------------------------------------
# 6. pgvector — PostgreSQL Extension for Vector Search
# -----------------------------------------------------------------------------
#   PROS:
#     - Uses your EXISTING PostgreSQL database — no new infrastructure!
#     - Full SQL power: JOIN vectors with your app tables
#     - ACID transactions — vectors are consistent with your other data
#     - If you already use PostgreSQL (like VaidyaBarta), this is a natural fit
#
#   LIMITATIONS:
#     - Slower than dedicated vector DBs for large-scale vector-only workloads
#     - Requires PostgreSQL 12+ and the pgvector extension
#     - Index building can be slow for millions of vectors
#
#   INSTALL: pip install langchain-postgres
#            (also: CREATE EXTENSION vector; in your PostgreSQL)
#
#   CODE EXAMPLE:
#     from langchain_postgres import PGVector
#
#     # Connection string to your PostgreSQL database
#     CONNECTION_STRING = "postgresql+psycopg://user:pass@localhost:5432/mydb"
#
#     vectorstore = PGVector.from_documents(
#         documents=chunks,
#         embedding=embeddings,
#         connection=CONNECTION_STRING,
#         collection_name="medical_docs",
#         # pre_delete_collection=True  # Uncomment to rebuild from scratch
#     )
#
#     # The beauty: you can now JOIN this with your regular SQL tables!
#     # SELECT d.content, p.patient_name
#     # FROM langchain_pg_embedding d
#     # JOIN patients p ON p.condition = d.metadata->>'category'
#
# =============================================================================


# =============================================================================
# STEP 1: LOAD DOCUMENTS FROM KNOWLEDGE BASE
# =============================================================================
# We load our medical_knowledge_base.json that was created by prepare_data.py.
# Each entry has "page_content" (the text) and "metadata" (source, category, etc.)
#
# We convert each JSON object into a LangChain Document object, which is the
# standard format that all LangChain components (splitters, vectorstores,
# retrievers, chains) understand.
# =============================================================================

def load_medical_documents():
    """
    Load medical documents from the JSON knowledge base file.

    Returns:
        list[Document]: List of LangChain Document objects ready for splitting.

    Raises:
        FileNotFoundError: If the knowledge base file doesn't exist.
            Run `python scripts/prepare_data.py` first to create it.
    """
    knowledge_base_path = PATHS["knowledge_base"]

    # Check if the knowledge base exists — give helpful error if not
    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {knowledge_base_path}\n"
            f"Run this first: python scripts/prepare_data.py"
        )

    # Load the JSON file
    # json.load() reads the file and parses JSON into Python objects
    # (lists, dicts, strings, numbers, etc.)
    with open(knowledge_base_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # Convert each JSON dict into a LangChain Document object
    # Document has two attributes:
    #   .page_content (str) — the actual text content
    #   .metadata (dict)    — structured info about the document (source, type, etc.)
    documents = []
    for item in raw_data:
        doc = Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {})  # .get() provides default if key missing
        )
        documents.append(doc)

    print(f"Loaded {len(documents)} documents from knowledge base")
    return documents


# =============================================================================
# STEP 2: SPLIT DOCUMENTS INTO CHUNKS
# =============================================================================
# Why split? Because:
#   1. Embedding models have token limits (~512 tokens for most models)
#   2. Smaller chunks = more precise retrieval (find exact relevant paragraph)
#   3. LLM context windows are limited — smaller chunks = fit more diverse info
#
# chunk_size=500:
#   ~500 characters per chunk. This is roughly 1-2 paragraphs.
#   Too small (100): Loses context, fragments mid-sentence
#   Too large (2000): Dilutes relevance, returns whole sections when you need a fact
#   500 is a good sweet spot for medical Q&A.
#
# chunk_overlap=50:
#   50 characters of overlap between consecutive chunks.
#   This prevents splitting in the middle of an important sentence.
#   Example: If a key fact is "Metformin is first-line for Type 2 diabetes",
#   overlap ensures this sentence appears in at least one complete chunk
#   even if it falls near a split boundary.
# =============================================================================

def split_documents(documents):
    """
    Split documents into smaller chunks for embedding.

    Args:
        documents (list[Document]): Full documents from the knowledge base.

    Returns:
        list[Document]: Smaller document chunks, each ~500 characters.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # Max characters per chunk
        chunk_overlap=50,     # Overlap between consecutive chunks
        # =====================================================================
        # How RecursiveCharacterTextSplitter works:
        #   It tries to split on these separators IN ORDER:
        #     1. "\n\n" (paragraph breaks) — best, keeps paragraphs intact
        #     2. "\n"   (line breaks)      — good, keeps lines intact
        #     3. " "    (spaces)           — ok, keeps words intact
        #     4. ""     (characters)       — last resort, splits mid-word
        #
        #   It picks the FIRST separator that produces chunks <= chunk_size.
        #   So paragraphs stay together when possible, and it only splits
        #   at word boundaries if paragraphs are too long.
        # =====================================================================
        separators=["\n\n", "\n", " ", ""],
        length_function=len,  # Count characters (not tokens). Simple and fast.
        # For more accurate token counting, you could use:
        #   length_function=tiktoken.encoding_for_model("gpt-4").encode
        #   But character counting is fine for our chunk sizes.
    )

    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


# =============================================================================
# STEP 3: BUILD FAISS VECTOR STORE
# =============================================================================
# FAISS.from_documents() does three things in one call:
#   1. Embeds each chunk using our embedding model (text -> 384-dim vector)
#   2. Builds a FAISS index (optimized data structure for nearest-neighbor search)
#   3. Stores the original documents alongside their vectors (for retrieval)
#
# Under the hood, FAISS uses IndexFlatL2 by default:
#   - "Flat" = brute-force search (compares query against ALL vectors)
#   - "L2" = Euclidean distance metric
#   - This is EXACT search — guaranteed to find the true nearest neighbors
#   - For <100K vectors, this is fast enough. For millions, use IndexIVFFlat
#     (approximate search that's 10-100x faster but slightly less accurate).
#
# The .save_local() method writes two files:
#   - index.faiss: The binary FAISS index (vectors + search structure)
#   - index.pkl:   Pickled Python data (documents, metadata, docstore mapping)
# =============================================================================

def build_vectorstore(save_path=None):
    """
    Build a FAISS vector store from the medical knowledge base.

    This loads documents, splits them into chunks, embeds them, and creates
    a FAISS index. The index is saved to disk for fast loading next time.

    Args:
        save_path (str or Path, optional): Where to save the FAISS index.
            Defaults to PATHS["vectorstore"] (project_root/vectorstore/).

    Returns:
        FAISS: A LangChain FAISS vectorstore object, ready for searching.
    """
    if save_path is None:
        save_path = PATHS["vectorstore"]

    # Ensure the save directory exists
    # parents=True creates parent dirs too; exist_ok=True doesn't error if exists
    Path(save_path).mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Building FAISS Vector Store")
    print("=" * 60)

    # Step 1: Load documents
    documents = load_medical_documents()

    # Step 2: Split into chunks
    chunks = split_documents(documents)

    # Step 3: Create FAISS index from chunks
    # This is where the magic happens:
    #   - Each chunk's page_content is sent through the embedding model
    #   - The resulting 384-dimensional vectors are added to the FAISS index
    #   - The original Document objects are stored in a docstore (for retrieval)
    print(f"\nEmbedding {len(chunks)} chunks (this may take a minute on first run)...")
    vectorstore = FAISS.from_documents(
        documents=chunks,       # List of Document objects to embed and index
        embedding=embeddings,   # The embedding model from config.py
    )

    # Step 4: Save to disk
    # save_local() writes index.faiss and index.pkl to the specified folder.
    # Next time, we can load_local() instead of re-embedding everything.
    vectorstore.save_local(str(save_path))
    print(f"Saved FAISS index to: {save_path}")

    return vectorstore


# =============================================================================
# STEP 4: LOAD EXISTING FAISS INDEX FROM DISK
# =============================================================================
# Loading is MUCH faster than building (~1 second vs ~30 seconds).
# Always try to load first; only rebuild if the index doesn't exist.
#
# SECURITY NOTE:
#   allow_dangerous_deserialization=True is REQUIRED since LangChain 0.2.
#   The index.pkl file uses Python's pickle format, which can execute arbitrary
#   code when loaded. This flag acknowledges the risk.
#   ONLY load index files YOU created — never load untrusted .pkl files!
# =============================================================================

def load_vectorstore(load_path=None):
    """
    Load a previously saved FAISS vector store from disk.

    Args:
        load_path (str or Path, optional): Where to load from.
            Defaults to PATHS["vectorstore"] (project_root/vectorstore/).

    Returns:
        FAISS: The loaded vectorstore, ready for searching.

    Raises:
        FileNotFoundError: If no saved index exists at the path.
            Call build_vectorstore() first.
    """
    if load_path is None:
        load_path = PATHS["vectorstore"]

    index_file = Path(load_path) / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            f"No FAISS index found at: {load_path}\n"
            f"Run build_vectorstore() first to create it."
        )

    print(f"Loading FAISS index from: {load_path}")
    vectorstore = FAISS.load_local(
        folder_path=str(load_path),
        embeddings=embeddings,
        # =====================================================================
        # allow_dangerous_deserialization:
        #   Since LangChain 0.2+, loading pickle files requires this flag.
        #   Pickle can execute arbitrary code — this flag means "I trust this file."
        #   NEVER set this True for files from untrusted sources!
        # =====================================================================
        allow_dangerous_deserialization=True,
    )

    print("FAISS index loaded successfully!")
    return vectorstore


# =============================================================================
# STEP 5: GET OR BUILD — Convenience Function
# =============================================================================
# A common pattern: try to load the existing index, build it if not found.
# This is what most of the downstream files (6_rag_chain.py, etc.) will use.
# =============================================================================

def get_vectorstore():
    """
    Get the FAISS vector store — loads from disk if available, builds if not.

    Returns:
        FAISS: Ready-to-use vectorstore.
    """
    try:
        return load_vectorstore()
    except FileNotFoundError:
        print("No existing index found. Building from scratch...")
        return build_vectorstore()


# =============================================================================
# RETRIEVER SEARCH TYPES EXPLAINED
# =============================================================================
#
# A "retriever" is a LangChain abstraction that wraps a vectorstore and provides
# a standard .invoke() / .get_relevant_documents() interface. This makes it easy
# to plug into chains (like our RAG chain in File 6).
#
# You create a retriever from any vectorstore with: vectorstore.as_retriever()
#
# There are THREE main search types you can choose from:
#
# ┌────────────────────────────────┬──────────────────────────────────────────┐
# │ Search Type                    │ How It Works                             │
# ├────────────────────────────────┼──────────────────────────────────────────┤
# │ "similarity" (default)         │ Return the k most similar documents.     │
# │                                │ Simple, fast, works great in most cases. │
# │                                │ Can return redundant/similar results.    │
# ├────────────────────────────────┼──────────────────────────────────────────┤
# │ "mmr"                          │ Maximal Marginal Relevance.              │
# │ (Maximal Marginal Relevance)   │ Balances RELEVANCE with DIVERSITY.       │
# │                                │ First picks the most relevant doc, then  │
# │                                │ picks docs that are relevant BUT ALSO    │
# │                                │ different from what's already selected.  │
# │                                │ Great when you want varied perspectives. │
# │                                │ Uses lambda_mult (0=max diversity,       │
# │                                │ 1=max relevance, default=0.5).           │
# ├────────────────────────────────┼──────────────────────────────────────────┤
# │ "similarity_score_threshold"   │ Only return docs with similarity score   │
# │                                │ ABOVE a threshold. Useful when you'd     │
# │                                │ rather return nothing than return bad     │
# │                                │ matches. Set score_threshold (0.0-1.0).  │
# └────────────────────────────────┴──────────────────────────────────────────┘
#
# CODE EXAMPLES:
#
#   # 1. Basic similarity search (default) — return top 4 most similar docs
#   retriever = vectorstore.as_retriever(
#       search_type="similarity",
#       search_kwargs={"k": 4}
#   )
#
#   # 2. MMR — return 4 docs that are relevant AND diverse
#   retriever = vectorstore.as_retriever(
#       search_type="mmr",
#       search_kwargs={
#           "k": 4,             # Number of docs to return
#           "fetch_k": 20,      # Fetch 20 candidates, then pick 4 diverse ones
#           "lambda_mult": 0.5  # 0.5 = balanced relevance + diversity
#       }
#   )
#
#   # 3. Score threshold — only return docs with score >= 0.7
#   retriever = vectorstore.as_retriever(
#       search_type="similarity_score_threshold",
#       search_kwargs={"score_threshold": 0.7}
#   )
#
# WHEN TO USE WHICH:
#   - Medical Q&A: "similarity" is usually best (you want the most accurate info)
#   - Summarization: "mmr" is better (you want diverse information, not repeats)
#   - Chatbot with fallback: "similarity_score_threshold" (say "I don't know"
#     when no docs are above threshold, instead of returning bad matches)
#
# =============================================================================


# =============================================================================
# SIMILARITY SEARCH METHODS — Direct Vectorstore Queries
# =============================================================================
#
# Besides using a retriever (which wraps the vectorstore), you can also query
# the vectorstore directly. Two main methods:
#
# 1. similarity_search(query, k=4):
#      Returns the top k Document objects. You get the content and metadata,
#      but NOT the similarity score.
#
#      docs = vectorstore.similarity_search("diabetes symptoms", k=3)
#      for doc in docs:
#          print(doc.page_content)
#          print(doc.metadata)
#
# 2. similarity_search_with_score(query, k=4):
#      Same as above, but ALSO returns the distance score for each result.
#      Returns list of (Document, float) tuples.
#
#      IMPORTANT: FAISS returns L2 DISTANCE, not similarity!
#        - LOWER score = MORE similar (0.0 = identical)
#        - HIGHER score = LESS similar
#        This is the opposite of cosine similarity where higher = better.
#
#      results = vectorstore.similarity_search_with_score("diabetes", k=3)
#      for doc, score in results:
#          print(f"Score: {score:.4f} | {doc.page_content[:80]}")
#
#   TIP: If you want cosine similarity (0-1, higher=better) instead of L2 distance,
#   and your embeddings are normalized (ours are — see config.py encode_kwargs),
#   then: cosine_similarity = 1 - (l2_distance^2 / 2)
#
# =============================================================================


# =============================================================================
# MAIN — Build Index, Run Sample Queries, Compare Search Strategies
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  5. Vector Stores & Retrievers — FAISS Demo")
    print("=" * 70)

    # =========================================================================
    # PART 1: Build or Load the FAISS Index
    # =========================================================================
    # Try loading first (fast, ~1s). If no index exists, build from scratch
    # (slower, ~30s on first run because it needs to embed all chunks).
    # =========================================================================

    vectorstore_path = PATHS["vectorstore"]

    index_file = vectorstore_path / "index.faiss"
    if index_file.exists():
        print("\nFound existing FAISS index. Loading from disk...")
        vectorstore = load_vectorstore(vectorstore_path)
    else:
        print("\nNo existing index found. Building from scratch...")
        vectorstore = build_vectorstore(vectorstore_path)

    # =========================================================================
    # VECTORSTORE STATS
    # =========================================================================
    # FAISS provides .index which is the raw FAISS index object.
    # .index.ntotal gives the total number of vectors stored.
    # .docstore is where LangChain stores the original Document objects.
    # =========================================================================

    print("\n" + "=" * 70)
    print("  Vectorstore Statistics")
    print("=" * 70)

    num_vectors = vectorstore.index.ntotal
    # The dimension (d) tells you the size of each vector (384 for our model)
    vector_dimension = vectorstore.index.d

    print(f"  Total vectors in index:  {num_vectors}")
    print(f"  Vector dimension:        {vector_dimension}")
    print(f"  Index type:              {type(vectorstore.index).__name__}")
    print(f"  Index stored at:         {vectorstore_path}")

    # =========================================================================
    # PART 2: Sample Medical Queries — Similarity Search with Scores
    # =========================================================================
    # We'll run 3 medical queries and show:
    #   - The retrieved document chunks
    #   - Their L2 distance scores (lower = more similar)
    #   - The metadata (source, category, etc.)
    # =========================================================================

    sample_queries = [
        "What are the symptoms of diabetes?",
        "Which tests are used to diagnose heart disease?",
        "What medications are used for hypertension treatment?",
    ]

    print("\n" + "=" * 70)
    print("  Sample Queries — similarity_search_with_score()")
    print("=" * 70)
    print("  NOTE: FAISS returns L2 DISTANCE. Lower = more similar.")
    print("        Score of 0.0 = identical match.")

    for i, query in enumerate(sample_queries, 1):
        print(f"\n{'─' * 70}")
        print(f"  Query {i}: \"{query}\"")
        print(f"{'─' * 70}")

        # similarity_search_with_score returns (Document, float) tuples
        # The float is the L2 distance — lower means more similar
        results_with_scores = vectorstore.similarity_search_with_score(
            query,
            k=3  # Return top 3 most similar chunks
        )

        for rank, (doc, score) in enumerate(results_with_scores, 1):
            # Truncate content for display (first 150 chars)
            content_preview = doc.page_content[:150].replace("\n", " ")
            category = doc.metadata.get("category", "unknown")

            print(f"\n  Result #{rank}:")
            print(f"    L2 Distance:  {score:.4f} (lower = more similar)")
            print(f"    Category:     {category}")
            print(f"    Content:      {content_preview}...")

    # =========================================================================
    # PART 3: Similarity Search vs MMR Search — Comparison
    # =========================================================================
    # Similarity search returns the TOP k most similar documents. But they
    # might all say basically the same thing (redundant).
    #
    # MMR (Maximal Marginal Relevance) balances relevance with diversity:
    #   - First pick the most relevant document
    #   - Then pick the next document that is relevant AND different
    #   - Repeat until you have k documents
    #
    # This is especially useful when:
    #   - You want to cover multiple aspects of a topic
    #   - Your knowledge base has many similar/overlapping chunks
    #   - You're building a summary that needs diverse information
    # =========================================================================

    comparison_query = "What are the symptoms of diabetes?"

    print("\n" + "=" * 70)
    print("  Similarity vs MMR Comparison")
    print("=" * 70)
    print(f"  Query: \"{comparison_query}\"")

    # --- Similarity Search (default) ---
    # Returns the 4 closest vectors, regardless of how similar they are to each other
    similarity_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    similarity_results = similarity_retriever.invoke(comparison_query)

    print(f"\n{'─' * 70}")
    print("  SIMILARITY SEARCH (top 4 most similar):")
    print(f"{'─' * 70}")
    for j, doc in enumerate(similarity_results, 1):
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  {j}. [{doc.metadata.get('category', '?')}] {preview}...")

    # --- MMR Search (diversity-aware) ---
    # Fetches 20 candidates, then picks 4 that are both relevant AND diverse
    mmr_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,              # Return 4 documents
            "fetch_k": 20,       # Consider top 20 candidates first
            "lambda_mult": 0.5,  # 0.5 = equal weight to relevance and diversity
            # lambda_mult explained:
            #   0.0 = maximum diversity (ignores relevance for diversity)
            #   0.5 = balanced (default, usually best)
            #   1.0 = maximum relevance (identical to similarity search)
        }
    )
    mmr_results = mmr_retriever.invoke(comparison_query)

    print(f"\n{'─' * 70}")
    print("  MMR SEARCH (top 4 — balanced relevance + diversity):")
    print(f"{'─' * 70}")
    for j, doc in enumerate(mmr_results, 1):
        preview = doc.page_content[:120].replace("\n", " ")
        print(f"  {j}. [{doc.metadata.get('category', '?')}] {preview}...")

    # --- Highlight the difference ---
    print(f"\n{'─' * 70}")
    print("  KEY DIFFERENCE:")
    print("    Similarity: May return 4 chunks that all say similar things")
    print("    MMR:        Picks chunks that cover different aspects")
    print("    For medical Q&A, try both and see which gives better answers!")
    print(f"{'─' * 70}")

    # =========================================================================
    # PART 4: Direct similarity_search() vs similarity_search_with_score()
    # =========================================================================
    # Showing the difference between the two methods:
    #   - similarity_search: returns Documents only (simpler API)
    #   - similarity_search_with_score: returns (Document, score) tuples
    # =========================================================================

    demo_query = "blood pressure medication"

    print("\n" + "=" * 70)
    print("  similarity_search() vs similarity_search_with_score()")
    print("=" * 70)
    print(f"  Query: \"{demo_query}\"\n")

    # Method 1: Without scores (simpler, just documents)
    print("  Method 1: similarity_search() — Documents only")
    docs_only = vectorstore.similarity_search(demo_query, k=2)
    for j, doc in enumerate(docs_only, 1):
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"    {j}. {preview}...")

    # Method 2: With scores (includes L2 distance)
    print("\n  Method 2: similarity_search_with_score() — Documents + Scores")
    docs_with_scores = vectorstore.similarity_search_with_score(demo_query, k=2)
    for j, (doc, score) in enumerate(docs_with_scores, 1):
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"    {j}. [L2: {score:.4f}] {preview}...")

    print("\n  TIP: Use with_score when you need to set quality thresholds")
    print("       (e.g., discard results with L2 distance > 1.5)")

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print(f"""
  What we built:
    - Loaded {num_vectors} vector embeddings into FAISS
    - Each vector has {vector_dimension} dimensions (from all-MiniLM-L6-v2)
    - Index saved to: {vectorstore_path}

  Three retriever search types:
    1. "similarity"                 — simple nearest neighbor (default)
    2. "mmr"                        — diverse results (relevance + variety)
    3. "similarity_score_threshold" — only results above a quality cutoff

  Two direct search methods:
    1. similarity_search()            — returns Documents
    2. similarity_search_with_score() — returns (Document, L2_distance)

  Next: python src/6_rag_chain.py — Combine retriever + LLM for medical Q&A!
""")
