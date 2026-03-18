"""
=============================================================================
6. RAG CHAIN — Retrieval Augmented Generation for Medical Q&A
=============================================================================

PURPOSE:
    This file is the CLIMAX of the entire RAG pipeline. We combine everything
    we built in files 1-5 into one complete system:

        User asks a medical question
            --> Retriever finds relevant document chunks from FAISS
            --> Those chunks become "context" in the prompt
            --> LLM reads the context + question and generates an answer
            --> We also extract source citations from the retrieved docs

    This is the core of VaidyaBarta's intelligence: instead of the LLM
    guessing from its training data alone, it looks up REAL medical documents
    first, then answers based on that evidence.

THE RAG PIPELINE — All 6 Files Working Together:
    File 1: Basic chains (LCEL)           --> learned prompt | llm | parser
    File 2: Document loaders              --> loaded raw medical text
    File 3: Text splitters                --> chunked into ~500-char pieces
    File 4: Embeddings                    --> text --> 384-dim vectors
    File 5: Vector stores                 --> FAISS index for fast search
    File 6: RAG chain (THIS FILE)         --> retriever + LLM = smart Q&A  <-- YOU ARE HERE

WHY RAG? (vs. just asking the LLM directly)
    Without RAG:
        User: "What is the dosage of Metformin for Type 2 diabetes?"
        LLM:  *generates from training data — might be outdated, might hallucinate*

    With RAG:
        User: "What is the dosage of Metformin for Type 2 diabetes?"
        Retriever: *finds 4 chunks from our medical knowledge base about Metformin*
        LLM:  *reads those chunks + the question, generates a grounded answer*
              *cites the sources it used*

    RAG gives you:
    1. ACCURACY — Answers grounded in YOUR verified medical documents
    2. FRESHNESS — Update the knowledge base, and answers update immediately
    3. TRANSPARENCY — You can see WHICH documents the answer came from
    4. CONTROL — You decide what information the LLM has access to

WHAT THIS FILE DOES:
    - Loads/builds the FAISS vectorstore (same pattern as file 5)
    - Creates a retriever from that vectorstore
    - Defines a medical-specific system prompt (VaidyaBarta context)
    - Builds a RAG chain using pure LCEL (pipe syntax)
    - Adds source citation extraction
    - Provides get_rag_chain() for importing in later files
    - Demos: 3 medical questions with sources, plus streaming output

USAGE:
    # Run standalone demo:
    python src/6_rag_chain.py

    # Import in other files:
    from six_rag_chain import get_rag_chain

=============================================================================
"""

import sys
import json
from pathlib import Path

# =============================================================================
# PATH SETUP — So Python can find our config.py and sibling modules
# =============================================================================
# sys.path.insert(0, ...) adds the src/ directory to Python's module search
# path at position 0 (front of the list, checked first). This lets us do
# "from config import ..." when running from any directory.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import llm, embeddings, PATHS


# =============================================================================
# IMPORTS — LangChain components for the RAG chain
# =============================================================================
#
# ChatPromptTemplate:
#   Creates the prompt with system instructions + context + question placeholders.
#   We used this in file 1 — now we add a {context} variable for retrieved docs.
#
# StrOutputParser:
#   Extracts plain text from AIMessage. Same as file 1.
#
# RunnablePassthrough:
#   The "do nothing" runnable from file 1. In a RAG chain, it passes the user's
#   question through unchanged while the retriever processes it in parallel.
#
# FAISS:
#   Our vector store from file 5. Stores document embeddings for fast search.
#
# RecursiveCharacterTextSplitter:
#   Our text splitter from file 3. Chunks documents into ~500-char pieces.
#
# Document:
#   LangChain's standard document class with .page_content and .metadata.
#
# =============================================================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# =============================================================================
# =============================================================================
#
#     SECTION 1:  DOCUMENT COMBINATION STRATEGIES — The 4 Approaches
#
# =============================================================================
# =============================================================================
#
# When a retriever finds, say, 4 document chunks relevant to a question,
# the RAG chain needs to COMBINE those chunks with the question and feed
# them to the LLM. There are 4 strategies for how to do this, and choosing
# the right one matters a LOT for quality, speed, and cost.
#
# ┌─────────────────┬───────────────────────────────────────────────────────────┐
# │ Strategy        │ How It Works                                              │
# ├─────────────────┼───────────────────────────────────────────────────────────┤
# │ 1. stuff        │ Concatenate ALL docs into one prompt. 1 LLM call.        │
# │ 2. map_reduce   │ Process each doc separately, then combine. N+1 calls.    │
# │ 3. refine       │ Build answer iteratively, one doc at a time. N calls.    │
# │ 4. map_rerank   │ Answer from each doc separately, pick the best. N calls. │
# └─────────────────┴───────────────────────────────────────────────────────────┘
#
# -----------------------------------------------------------------------------
# STRATEGY 1: STUFF (Chosen for this project)
# -----------------------------------------------------------------------------
# The simplest approach. Take ALL retrieved documents, concatenate their text,
# and stuff everything into a single prompt alongside the question.
#
# How it works:
#   Retrieved docs: [Doc1, Doc2, Doc3, Doc4]
#   Prompt:
#     System: You are a medical assistant...
#     Human:  Context: {Doc1 text + Doc2 text + Doc3 text + Doc4 text}
#             Question: What are the symptoms of diabetes?
#
#   --> 1 LLM call --> Answer
#
# PROS:
#   - Simplest to implement (just concatenate and send)
#   - Only 1 LLM call (fastest, cheapest)
#   - LLM sees ALL context at once (can cross-reference between docs)
#   - Perfect when total context fits within the LLM's context window
#
# CONS:
#   - Fails if total document text exceeds the context window
#   - For very long contexts, LLM may suffer "lost in the middle" problem
#     (pays less attention to information in the middle of the prompt)
#
# WHEN TO USE:
#   - Small to medium retrieval sets (4-10 chunks of ~500 chars each)
#   - When you have a large context window (Llama 3.3 has 128K tokens)
#   - For our medical Q&A: 4 chunks * 500 chars = ~2000 chars = ~500 tokens
#     This is TINY compared to 128K — stuff strategy is perfect.
#
# CODE (what we use below):
#   rag_chain = (
#       {"context": retriever | format_docs, "question": RunnablePassthrough()}
#       | prompt | llm | StrOutputParser()
#   )
#
# -----------------------------------------------------------------------------
# STRATEGY 2: MAP_REDUCE
# -----------------------------------------------------------------------------
# Process each document SEPARATELY with the LLM, then combine all the
# individual answers into a final summary.
#
# How it works:
#   Step 1 (Map): For each doc, ask: "Based on this doc, answer the question"
#     Doc1 --> LLM --> Answer1 ("Diabetes symptoms include...")
#     Doc2 --> LLM --> Answer2 ("Patients often experience...")
#     Doc3 --> LLM --> Answer3 ("Common signs are...")
#     Doc4 --> LLM --> Answer4 ("Type 2 diabetes presents with...")
#
#   Step 2 (Reduce): Combine all individual answers
#     [Answer1 + Answer2 + Answer3 + Answer4] --> LLM --> Final Answer
#
#   Total: N + 1 LLM calls (4 map + 1 reduce = 5 calls for 4 docs)
#
# PROS:
#   - Can handle UNLIMITED documents (each map call is independent)
#   - Map calls can run IN PARALLEL (fast with async)
#   - Each map call only sees one doc (never exceeds context window)
#
# CONS:
#   - N+1 LLM calls = expensive and slower for small doc sets
#   - Map step loses cross-document context (each doc is processed in isolation)
#   - Reduce step may struggle to reconcile contradictory individual answers
#
# WHEN TO USE:
#   - Summarizing a large number of documents (50+ chunks)
#   - When total context exceeds the LLM's context window
#   - When you need to process documents in parallel at scale
#
# CODE EXAMPLE (using LangChain helpers):
#   from langchain.chains import MapReduceDocumentsChain, ReduceDocumentsChain
#   from langchain.chains.combine_documents.stuff import StuffDocumentsChain
#   from langchain.chains import LLMChain
#
#   # Map: process each doc individually
#   map_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Summarize this medical document."),
#       ("human", "{page_content}"),
#   ])
#   map_chain = map_prompt | llm | StrOutputParser()
#
#   # Reduce: combine all summaries into one answer
#   reduce_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Combine these summaries into a single answer."),
#       ("human", "{summaries}"),
#   ])
#   reduce_chain = reduce_prompt | llm | StrOutputParser()
#
# -----------------------------------------------------------------------------
# STRATEGY 3: REFINE
# -----------------------------------------------------------------------------
# Start with the first document and generate an initial answer. Then, for each
# subsequent document, REFINE the answer by incorporating new information.
# The answer gets progressively better as more documents are processed.
#
# How it works:
#   Step 1: Doc1 + Question --> LLM --> Draft Answer v1
#   Step 2: Doc2 + Draft v1 --> LLM --> Draft Answer v2 (refined)
#   Step 3: Doc3 + Draft v2 --> LLM --> Draft Answer v3 (refined)
#   Step 4: Doc4 + Draft v3 --> LLM --> Final Answer
#
#   Total: N LLM calls (4 calls for 4 docs, sequential — cannot parallelize)
#
# PROS:
#   - Each step only processes ONE document (fits any context window)
#   - Answer quality improves with each step (iterative refinement)
#   - Can handle many documents without exceeding context limits
#   - The LLM can weigh and reconcile information from multiple docs
#
# CONS:
#   - Strictly SEQUENTIAL — cannot parallelize (each step needs the previous answer)
#   - N LLM calls, all sequential = SLOWEST strategy
#   - Order of documents matters (first docs have more influence)
#   - Later documents may cause the LLM to "forget" earlier nuances
#
# WHEN TO USE:
#   - When you need the HIGHEST QUALITY answer and can afford the latency
#   - When documents might contain contradictory information that needs reconciliation
#   - Long-form answer generation (reports, summaries)
#
# CODE EXAMPLE:
#   # Pseudocode — LangChain provides RefineDocumentsChain
#   initial_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Answer the question using this document."),
#       ("human", "Document: {doc}\nQuestion: {question}"),
#   ])
#
#   refine_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Refine your previous answer using this new document."),
#       ("human", "Previous answer: {prev_answer}\nNew document: {doc}\nQuestion: {question}"),
#   ])
#
#   # Process: initial(doc1) -> refine(doc2) -> refine(doc3) -> refine(doc4)
#
# -----------------------------------------------------------------------------
# STRATEGY 4: MAP_RERANK
# -----------------------------------------------------------------------------
# Similar to map_reduce's map step, but instead of combining answers, each
# document's answer is SCORED, and the highest-scoring answer wins.
#
# How it works:
#   Doc1 + Question --> LLM --> Answer1 + Score: 0.7
#   Doc2 + Question --> LLM --> Answer2 + Score: 0.9  <-- highest!
#   Doc3 + Question --> LLM --> Answer3 + Score: 0.3
#   Doc4 + Question --> LLM --> Answer4 + Score: 0.6
#
#   Final Answer = Answer2 (score 0.9)
#
#   Total: N LLM calls (parallelizable)
#
# PROS:
#   - Each doc is processed independently (parallelizable)
#   - No information loss from summarization
#   - The "best" answer is chosen, not a compromise/blend
#   - Works well when the answer is likely in ONE specific document
#
# CONS:
#   - N LLM calls (expensive for many docs)
#   - Discards information from lower-ranked docs
#   - Cannot combine insights from multiple documents
#   - Requires the LLM to self-score (which it may do inconsistently)
#
# WHEN TO USE:
#   - Factual questions with ONE correct answer (e.g., "What is the dosage of X?")
#   - When you want to find THE SINGLE BEST document match
#   - When documents are independent (answers don't need to be combined)
#
# CODE EXAMPLE:
#   # The LLM must return both an answer AND a confidence score
#   rerank_prompt = ChatPromptTemplate.from_messages([
#       ("system",
#        "Answer the question using ONLY this document. "
#        "Also rate your confidence from 0.0 to 1.0. "
#        "Format: ANSWER: <answer>\nSCORE: <float>"),
#       ("human", "Document: {doc}\nQuestion: {question}"),
#   ])
#
#   # Process all docs, parse scores, return highest-scored answer
#
# -----------------------------------------------------------------------------
# SUMMARY — Which strategy to use:
# -----------------------------------------------------------------------------
#
# ┌─────────────────┬────────────┬──────────────┬───────────────────────────────┐
# │ Strategy        │ LLM Calls  │ Speed        │ Best For                      │
# ├─────────────────┼────────────┼──────────────┼───────────────────────────────┤
# │ stuff           │ 1          │ Fastest      │ Small context, most cases  <--│
# │ map_reduce      │ N+1        │ Medium (||)  │ Many docs, summarization      │
# │ refine          │ N (serial) │ Slowest      │ Highest quality, sequential   │
# │ map_rerank      │ N (||)     │ Medium (||)  │ Single best answer            │
# └─────────────────┴────────────┴──────────────┴───────────────────────────────┘
#
# FOR THIS PROJECT: STUFF
#   Our retriever returns 4 chunks * ~500 chars = ~2000 chars = ~500 tokens.
#   Llama 3.3 has a 128K context window. 500 tokens is 0.4% of the window.
#   Stuff is perfect — simple, fast, and the LLM can cross-reference all docs.
#
# =============================================================================


# =============================================================================
# =============================================================================
#
#     SECTION 2:  LOADING / BUILDING THE FAISS VECTORSTORE
#
# =============================================================================
# =============================================================================
#
# We replicate the load/build pattern from 5_vector_store.py here so this
# file is self-contained and runnable on its own. The pattern is:
#   1. Check if a saved FAISS index exists on disk
#   2. If yes: load it (fast, ~1 second)
#   3. If no:  load the JSON knowledge base, split into chunks, embed,
#              create FAISS index, save to disk (slower, ~30 seconds)
#
# WHY REPLICATE instead of importing from 5_vector_store?
#   Importing "5_vector_store" is awkward because Python module names
#   can't start with a digit. You'd need importlib or renaming.
#   For educational clarity, we keep the logic inline and self-contained.
# =============================================================================


def _load_and_build_vectorstore():
    """
    Load the FAISS vectorstore from disk, or build it from scratch if not found.

    This is the same load/build pattern from 5_vector_store.py:
      - Tries to load from PATHS["vectorstore"] (fast)
      - If not found, loads JSON -> splits -> embeds -> saves FAISS index

    Returns:
        FAISS: A ready-to-search vectorstore.
    """
    vectorstore_path = PATHS["vectorstore"]
    index_file = Path(vectorstore_path) / "index.faiss"

    # =========================================================================
    # CASE 1: Index exists on disk — load it (fast path, ~1 second)
    # =========================================================================
    if index_file.exists():
        print(f"Loading existing FAISS index from: {vectorstore_path}")
        vectorstore = FAISS.load_local(
            folder_path=str(vectorstore_path),
            embeddings=embeddings,
            # allow_dangerous_deserialization is REQUIRED since LangChain 0.2+.
            # The index.pkl file uses Python's pickle, which can execute arbitrary
            # code. This flag says "I trust this file." Only set True for YOUR files!
            allow_dangerous_deserialization=True,
        )
        print(f"Loaded FAISS index with {vectorstore.index.ntotal} vectors.")
        return vectorstore

    # =========================================================================
    # CASE 2: No index on disk — build from scratch (slow path, ~30 seconds)
    # =========================================================================
    print("No existing FAISS index found. Building from scratch...")

    # Step 2a: Load the medical knowledge base JSON
    knowledge_base_path = PATHS["knowledge_base"]
    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {knowledge_base_path}\n"
            f"Run this first: python scripts/prepare_data.py"
        )

    with open(knowledge_base_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # Convert each JSON dict into a LangChain Document
    documents = []
    for item in raw_data:
        doc = Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {}),
        )
        documents.append(doc)
    print(f"Loaded {len(documents)} documents from knowledge base.")

    # Step 2b: Split documents into smaller chunks
    # Same settings as file 3 and file 5: 500 chars, 50 overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    # Step 2c: Create FAISS index from chunks
    # FAISS.from_documents() embeds each chunk and builds the search index
    print(f"Embedding {len(chunks)} chunks (this may take a minute on first run)...")
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    # Step 2d: Save to disk for fast loading next time
    Path(vectorstore_path).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(vectorstore_path))
    print(f"Saved FAISS index to: {vectorstore_path}")
    print(f"Built FAISS index with {vectorstore.index.ntotal} vectors.")

    return vectorstore


# =============================================================================
# =============================================================================
#
#     SECTION 3:  FORMAT DOCS — Converting Document Objects to Text
#
# =============================================================================
# =============================================================================
#
# The retriever returns a list of Document objects, but the LLM prompt needs
# a plain STRING (the context). format_docs bridges this gap.
#
# Each Document has:
#   .page_content  — the actual text ("Diabetes is a chronic condition...")
#   .metadata      — dict with source, category, etc.
#
# format_docs takes the list and joins the page_content strings together,
# separated by double newlines, so the LLM gets one clean block of context.
#
# WHY A SEPARATE FUNCTION?
#   Because it plugs into the LCEL chain as a Runnable step:
#     retriever | format_docs
#   The pipe operator auto-wraps it in a RunnableLambda.
#   This is the same pattern we previewed in file 1 (Section 5).
#
# =============================================================================


def format_docs(docs):
    """
    Format a list of Document objects into a single string for the LLM prompt.

    Each document's text is separated by double newlines for readability.
    This function is used inside the LCEL chain:
        retriever | format_docs  -->  feeds into {context} placeholder

    Args:
        docs (list[Document]): Retrieved documents from the vectorstore.

    Returns:
        str: All documents' page_content joined with double newlines.

    Example:
        >>> docs = [Document(page_content="Diabetes is..."),
        ...         Document(page_content="Symptoms include...")]
        >>> format_docs(docs)
        'Diabetes is...\\n\\nSymptoms include...'
    """
    # -------------------------------------------------------------------------
    # join() is the standard Python way to concatenate strings with a separator.
    # "\n\n" gives a blank line between each document — makes the context
    # easier for the LLM to parse (each doc is visually separated).
    #
    # ALTERNATIVE APPROACHES:
    #   1. Number each doc: f"{i+1}. {doc.page_content}" (helps LLM reference docs)
    #   2. Include metadata: f"[Source: {doc.metadata['source']}]\n{doc.page_content}"
    #   3. XML tags: f"<doc>{doc.page_content}</doc>" (some LLMs respond well to this)
    #
    # We keep it simple here. The numbered/tagged approach is better for
    # production systems where source attribution matters more.
    # -------------------------------------------------------------------------
    return "\n\n".join(doc.page_content for doc in docs)


# =============================================================================
# =============================================================================
#
#     SECTION 4:  SOURCE CITATION SUPPORT
#
# =============================================================================
# =============================================================================
#
# One of RAG's biggest advantages over plain LLM Q&A is TRANSPARENCY.
# The user can see exactly which documents the answer came from. This is
# critical for medical applications — a doctor needs to verify the source,
# not just trust a black-box answer.
#
# This function extracts source information from the retrieved documents'
# metadata and deduplicates them. We call it alongside the RAG chain to
# provide citations with every answer.
# =============================================================================


def get_sources(docs):
    """
    Extract unique source citations from a list of retrieved Document objects.

    Reads each document's metadata to find source identifiers (like file names,
    URLs, or categories). Returns a deduplicated list so the user knows exactly
    which knowledge base entries contributed to the answer.

    Args:
        docs (list[Document]): Retrieved documents from the vectorstore.

    Returns:
        list[dict]: A list of unique source dicts, each containing available
                    metadata fields like 'source', 'category', 'doc_type', etc.

    Example:
        >>> docs = [
        ...     Document(page_content="...", metadata={"source": "diabetes.txt", "category": "endocrine"}),
        ...     Document(page_content="...", metadata={"source": "diabetes.txt", "category": "endocrine"}),
        ...     Document(page_content="...", metadata={"source": "heart.txt", "category": "cardiology"}),
        ... ]
        >>> get_sources(docs)
        [
            {'source': 'diabetes.txt', 'category': 'endocrine'},
            {'source': 'heart.txt', 'category': 'cardiology'},
        ]
    """
    # -------------------------------------------------------------------------
    # We use a set of tuples for deduplication because:
    #   - Dicts are not hashable (can't put them in a set)
    #   - But tuples of (key, value) pairs ARE hashable
    #   - Convert dict -> sorted tuple of items -> add to set -> convert back
    #
    # WHY SORTED? dict.items() order is insertion-order in Python 3.7+,
    # but sorting ensures consistent comparison for deduplication.
    # -------------------------------------------------------------------------
    seen = set()
    unique_sources = []

    for doc in docs:
        metadata = doc.metadata
        if not metadata:
            continue

        # Create a hashable representation of the metadata for dedup
        # We only use source-related fields, not all metadata
        source_key = tuple(sorted(metadata.items()))

        if source_key not in seen:
            seen.add(source_key)
            unique_sources.append(dict(metadata))

    return unique_sources


# =============================================================================
# =============================================================================
#
#     SECTION 5:  THE RAG PROMPT — Medical System Instructions
#
# =============================================================================
# =============================================================================
#
# This is the most important part of the RAG chain for medical applications.
# The system prompt controls the LLM's behavior, tone, and safety guardrails.
#
# KEY ELEMENTS of our medical prompt:
#   1. ROLE:       "You are a medical assistant for VaidyaBarta"
#   2. TASK:       "Use the following context to answer"
#   3. SAFETY:     "If unsure, say so"
#   4. GUARDRAIL:  "Always recommend consulting a healthcare professional"
#   5. CONTEXT:    {context} placeholder filled by the retriever
#   6. QUESTION:   {question} placeholder filled by the user
#
# PROMPT ENGINEERING TIPS FOR MEDICAL RAG:
#   - Be explicit about grounding: "Answer ONLY based on the provided context"
#     prevents hallucination (making up facts not in the docs)
#   - Include a fallback instruction: "If the context doesn't contain the
#     answer, say 'I don't have information about that'" — this is better
#     than the LLM guessing
#   - Add safety disclaimers in the system prompt so they're ALWAYS present
#     (users can't remove system instructions via their input)
#   - Keep the system prompt concise — too long and the LLM may ignore parts
# =============================================================================

# The RAG prompt template with {context} and {question} placeholders
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a medical assistant for VaidyaBarta application. "
        "Use the following context to answer. "
        "If unsure, say so. "
        "Always recommend consulting a healthcare professional.\n\n"
        "Context:\n{context}"
    ),
    (
        "human",
        "{question}"
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BREAKDOWN — What happens at runtime:
# ─────────────────────────────────────────────────────────────────────────────
#
# When the chain runs with question = "What are symptoms of diabetes?":
#
#   1. Retriever finds 4 relevant chunks about diabetes
#   2. format_docs joins them into one string
#   3. The prompt becomes:
#
#      System: You are a medical assistant for VaidyaBarta application.
#              Use the following context to answer.
#              If unsure, say so.
#              Always recommend consulting a healthcare professional.
#
#              Context:
#              Diabetes Mellitus Type 2 is a chronic metabolic disorder
#              characterized by high blood sugar levels...
#
#              Common symptoms include increased thirst, frequent urination,
#              fatigue, and blurred vision...
#
#              [... more retrieved chunks ...]
#
#      Human: What are symptoms of diabetes?
#
#   4. LLM reads the context and generates a grounded answer
#   5. StrOutputParser extracts the text
#
# ─────────────────────────────────────────────────────────────────────────────


# =============================================================================
# =============================================================================
#
#     SECTION 6:  BUILDING THE RAG CHAIN WITH PURE LCEL
#
# =============================================================================
# =============================================================================
#
# This is where everything comes together. We build the RAG chain using
# LangChain Expression Language (LCEL) — the pipe (|) syntax from file 1.
#
# THE RAG CHAIN ARCHITECTURE:
#
#   User Question (string)
#        |
#        |── (goes to BOTH in parallel via RunnableParallel dict)
#        |
#        ├──> retriever | format_docs  ──> context (string)
#        |                                    |
#        └──> RunnablePassthrough()    ──> question (string)
#                                           |
#                ┌──────────────────────────┘
#                |
#                v
#        {"context": "...", "question": "..."}
#                |
#                v
#        ChatPromptTemplate (RAG_PROMPT)
#                |
#                v
#        [SystemMessage(context=...), HumanMessage(question=...)]
#                |
#                v
#            ChatGroq LLM
#                |
#                v
#            AIMessage
#                |
#                v
#         StrOutputParser
#                |
#                v
#          Plain string answer
#
# THE KEY INSIGHT — The dict {} step:
#   {"context": retriever | format_docs, "question": RunnablePassthrough()}
#
#   This is a RunnableParallel in disguise. When you put a dict in a chain,
#   LangChain auto-converts it to RunnableParallel. It takes the input
#   (the user's question string) and:
#     - Passes it to `retriever | format_docs` --> produces "context"
#     - Passes it to `RunnablePassthrough()`   --> produces "question" (unchanged)
#     - Combines both outputs into: {"context": "...", "question": "..."}
#
#   This dict is exactly what the prompt template needs (it has {context}
#   and {question} placeholders).
#
# =============================================================================


def get_rag_chain():
    """
    Build and return the complete RAG chain.

    This is the main entry point for other files to use the RAG chain.
    It loads/builds the vectorstore, creates a retriever, and assembles
    the LCEL chain.

    Returns:
        tuple: (rag_chain, retriever)
            - rag_chain: The complete LCEL chain (invoke with a question string)
            - retriever: The vectorstore retriever (for extracting sources separately)

    Usage:
        from six_rag_chain import get_rag_chain
        rag_chain, retriever = get_rag_chain()
        answer = rag_chain.invoke("What are the symptoms of diabetes?")
        sources = retriever.invoke("What are the symptoms of diabetes?")
    """
    # =========================================================================
    # STEP 1: Load or build the FAISS vectorstore
    # =========================================================================
    vectorstore = _load_and_build_vectorstore()

    # =========================================================================
    # STEP 2: Create a retriever from the vectorstore
    # =========================================================================
    # as_retriever() wraps the vectorstore in a Retriever interface.
    # A Retriever is a Runnable that takes a string query and returns
    # a list of Documents. This makes it composable with LCEL pipes.
    #
    # search_type="similarity" — basic nearest-neighbor search (default)
    # search_kwargs={"k": 4}  — return the top 4 most relevant chunks
    #
    # WHY k=4?
    #   - 4 chunks * ~500 chars = ~2000 chars of context
    #   - Enough for diverse information without overwhelming the LLM
    #   - Groq's Llama 3.3 can handle much more, but focused context = better answers
    #   - You can tune this: k=2 for short answers, k=8 for comprehensive ones
    # =========================================================================
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    # =========================================================================
    # STEP 3: Build the RAG chain with pure LCEL
    # =========================================================================
    # This is the culmination of everything we've learned:
    #
    # READING THE CHAIN LEFT TO RIGHT:
    #
    #   {"context": retriever | format_docs, "question": RunnablePassthrough()}
    #       ^                                     ^
    #       |                                     |
    #       | retriever takes the question,       | RunnablePassthrough passes
    #       | searches FAISS, returns docs.       | the question through as-is.
    #       | format_docs joins doc texts          |
    #       | into one string.                    |
    #       |                                     |
    #       └──────────── both produce ───────────┘
    #                        |
    #                        v
    #               {"context": "...", "question": "..."}
    #                        |
    #                  | RAG_PROMPT  -- fills in {context} and {question}
    #                  | llm        -- generates answer from context + question
    #                  | StrOutputParser()  -- extracts plain text
    #                        |
    #                        v
    #                  "The symptoms of diabetes include..."
    #
    # =========================================================================

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


# =============================================================================
# =============================================================================
#
#     SECTION 7:  ALTERNATIVE APPROACH — LangChain Helper Functions
#
# =============================================================================
# =============================================================================
#
# The pure LCEL approach above is clean and educational, but LangChain also
# provides two helper functions that bundle the retrieval + prompt + LLM
# into a pre-built chain. These are useful for production code where you
# want less boilerplate.
#
# ─────────────────────────────────────────────────────────────────────────────
# HELPER 1: create_stuff_documents_chain
# ─────────────────────────────────────────────────────────────────────────────
# Creates a chain that takes a list of Documents + a question and "stuffs"
# all the docs into the prompt. This is the "stuff" strategy as a reusable
# chain component.
#
#   from langchain.chains.combine_documents import create_stuff_documents_chain
#
#   # The prompt MUST have a {context} variable (where docs go)
#   prompt = ChatPromptTemplate.from_messages([
#       ("system", "Answer using this context:\n\n{context}"),
#       ("human", "{input}"),  # NOTE: uses {input}, not {question}
#   ])
#
#   stuff_chain = create_stuff_documents_chain(llm, prompt)
#
#   # Use directly (pass documents manually):
#   answer = stuff_chain.invoke({
#       "input": "What is diabetes?",
#       "context": [Document(page_content="Diabetes is...")]
#   })
#
# ─────────────────────────────────────────────────────────────────────────────
# HELPER 2: create_retrieval_chain
# ─────────────────────────────────────────────────────────────────────────────
# Wraps a retriever + a stuff_chain into one complete RAG chain. Handles
# the retrieval step automatically.
#
#   from langchain.chains import create_retrieval_chain
#
#   # Combine: retriever (finds docs) + stuff_chain (processes docs + question)
#   rag_chain = create_retrieval_chain(retriever, stuff_chain)
#
#   # Invoke with just the question — retriever handles the rest
#   result = rag_chain.invoke({"input": "What are symptoms of diabetes?"})
#
#   # The result is a dict with:
#   #   result["answer"]   — the LLM's text response
#   #   result["context"]  — the retrieved Document objects (for source citation!)
#   #   result["input"]    — the original question
#
#   # THIS IS NICE because you get sources FOR FREE in result["context"]!
#   # With our pure LCEL approach, we need to call the retriever separately.
#
# ─────────────────────────────────────────────────────────────────────────────
# WHY WE CHOSE PURE LCEL INSTEAD:
# ─────────────────────────────────────────────────────────────────────────────
# 1. EDUCATIONAL: You see exactly what happens at each step (no hidden magic)
# 2. FLEXIBLE: Easy to modify, add steps, swap components
# 3. TRANSPARENT: The chain is one readable expression
# 4. STREAMING: Pure LCEL chains stream tokens naturally
#
# The helper functions are great for production, but for learning, pure LCEL
# teaches you the mechanics. Once you understand the mechanics, the helpers
# are just convenient shortcuts.
#
# ─────────────────────────────────────────────────────────────────────────────
# FULL EXAMPLE — Helper approach (for reference):
# ─────────────────────────────────────────────────────────────────────────────
#
#   from langchain.chains.combine_documents import create_stuff_documents_chain
#   from langchain.chains import create_retrieval_chain
#   from langchain_core.prompts import ChatPromptTemplate
#
#   prompt = ChatPromptTemplate.from_messages([
#       ("system",
#        "You are a medical assistant for VaidyaBarta application. "
#        "Use the following context to answer. If unsure, say so. "
#        "Always recommend consulting a healthcare professional.\n\n"
#        "Context:\n{context}"),
#       ("human", "{input}"),
#   ])
#
#   stuff_chain = create_stuff_documents_chain(llm, prompt)
#   rag_chain = create_retrieval_chain(retriever, stuff_chain)
#
#   result = rag_chain.invoke({"input": "What are symptoms of diabetes?"})
#   print(result["answer"])
#   print(result["context"])  # The retrieved documents — free source citations!
#
# =============================================================================


# =============================================================================
# =============================================================================
#
#     SECTION 8:  MAIN — Demo with Medical Questions, Sources, and Streaming
#
# =============================================================================
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  6. RAG Chain — Retrieval Augmented Generation for Medical Q&A")
    print("=" * 70)

    # =========================================================================
    # PART 1: Build the RAG chain
    # =========================================================================

    print("\n--- Building the RAG chain ---\n")
    rag_chain, retriever = get_rag_chain()
    print("\nRAG chain is ready!\n")

    # =========================================================================
    # PART 2: Ask 3 medical questions — show question, sources, and answer
    # =========================================================================
    # For each question, we:
    #   1. Run the retriever to get source documents (for citation)
    #   2. Run the full RAG chain to get the answer
    #   3. Display everything together
    #
    # NOTE: We call the retriever separately from the chain because our pure
    # LCEL chain only returns the final text answer, not the intermediate
    # retrieved docs. The helper approach (create_retrieval_chain) would give
    # us both in one call — see Section 7 comments for that alternative.
    # =========================================================================

    medical_questions = [
        "What are the common symptoms of Type 2 diabetes?",
        "How is hypertension diagnosed and what are the treatment options?",
        "What are the risk factors for heart disease?",
    ]

    print("=" * 70)
    print("  Medical Q&A with Source Citations")
    print("=" * 70)

    for i, question in enumerate(medical_questions, 1):
        print(f"\n{'─' * 70}")
        print(f"  Question {i}: {question}")
        print(f"{'─' * 70}")

        # -----------------------------------------------------------------
        # Step A: Retrieve relevant documents (for source citation)
        # -----------------------------------------------------------------
        # retriever.invoke() takes a string query, searches FAISS, and
        # returns the top-k most similar Document objects.
        # We do this as a separate call so we can extract source metadata.
        # -----------------------------------------------------------------
        retrieved_docs = retriever.invoke(question)

        # Extract and display source citations
        sources = get_sources(retrieved_docs)
        print(f"\n  Sources ({len(sources)} unique):")
        for j, source in enumerate(sources, 1):
            # Display whatever metadata fields are available
            source_name = source.get("source", source.get("doc_type", "unknown"))
            category = source.get("category", "N/A")
            print(f"    {j}. {source_name} [category: {category}]")

        # -----------------------------------------------------------------
        # Step B: Run the full RAG chain to get the answer
        # -----------------------------------------------------------------
        # rag_chain.invoke() does everything:
        #   1. Passes the question to the retriever (finds docs)
        #   2. Formats docs into context text
        #   3. Fills in the prompt template
        #   4. Sends to LLM
        #   5. Parses the output to a string
        #
        # The input is just a string (the question), NOT a dict!
        # That's because RunnablePassthrough() and the retriever both
        # accept a raw string. The dict conversion happens inside the chain.
        # -----------------------------------------------------------------
        print(f"\n  Answer:")
        answer = rag_chain.invoke(question)
        print(f"  {answer}")

    # =========================================================================
    # PART 3: Streaming output for one question
    # =========================================================================
    # .stream() yields tokens as the LLM generates them, giving a real-time
    # "typing" effect. This is critical for medical chatbot UX — users
    # shouldn't stare at a blank screen for 3-5 seconds.
    #
    # HOW STREAMING WORKS IN A RAG CHAIN:
    #   1. Retriever runs to completion first (you can't stream a search)
    #   2. Prompt template formats instantly
    #   3. LLM starts generating tokens -> streamed one-by-one
    #   4. StrOutputParser extracts text from each token chunk
    #   5. You get small text chunks yielded by the iterator
    #
    # So the retrieval step adds ~1 second of initial delay, then tokens
    # start flowing. The user sees: brief pause -> text starts appearing.
    # =========================================================================

    streaming_question = "What lifestyle changes can help manage high blood pressure?"

    print(f"\n{'─' * 70}")
    print(f"  Streaming Demo")
    print(f"{'─' * 70}")
    print(f"\n  Question: {streaming_question}")

    # Show sources first
    stream_docs = retriever.invoke(streaming_question)
    stream_sources = get_sources(stream_docs)
    print(f"\n  Sources ({len(stream_sources)} unique):")
    for j, source in enumerate(stream_sources, 1):
        source_name = source.get("source", source.get("doc_type", "unknown"))
        category = source.get("category", "N/A")
        print(f"    {j}. {source_name} [category: {category}]")

    print(f"\n  Answer (streaming):\n  ", end="")

    # -----------------------------------------------------------------
    # .stream() returns an iterator of string chunks.
    # Each chunk is a small piece of the LLM's response (a few tokens).
    # We print each chunk immediately with end="" and flush=True to
    # create the real-time "typing" effect in the terminal.
    #
    # flush=True is important! Without it, Python buffers the output
    # and you might see big chunks appear at once instead of smooth streaming.
    # -----------------------------------------------------------------
    for chunk in rag_chain.stream(streaming_question):
        print(chunk, end="", flush=True)

    print()  # Final newline after streaming completes

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print(f"\n{'=' * 70}")
    print("  Summary")
    print("=" * 70)
    print("""
  What we built:
    - A complete RAG (Retrieval Augmented Generation) chain for medical Q&A
    - Uses FAISS vectorstore to retrieve relevant medical document chunks
    - Medical-specific system prompt with VaidyaBarta branding and safety guardrails
    - Source citation extraction for transparency and trust
    - Pure LCEL chain: retriever | format_docs --> prompt --> LLM --> parser

  4 Document Combination Strategies (we use "stuff"):
    1. stuff       — concatenate all docs, 1 LLM call (fastest, chosen)
    2. map_reduce  — process each doc separately, combine (scalable)
    3. refine      — iteratively improve answer (highest quality)
    4. map_rerank  — score each doc's answer, pick best (factual Q&A)

  Two chain-building approaches:
    1. Pure LCEL (our approach)  — transparent, educational, flexible
    2. Helper functions          — create_retrieval_chain + create_stuff_documents_chain

  Key functions:
    get_rag_chain()  — returns (rag_chain, retriever), importable by later files
    format_docs()    — converts Document list to string for LLM context
    get_sources()    — extracts unique source citations from retrieved docs

  Next: Continue building VaidyaBarta with agents, tools, and memory!
""")
