"""
=============================================================================
7. CONVERSATION MEMORY — Multi-Turn RAG with Session-Based Chat History
=============================================================================

PURPOSE:
    This file teaches you how to add MEMORY to a RAG chain so it can handle
    multi-turn conversations. Without memory, every question is treated as
    if it's the first — the LLM has no idea what you talked about before.

    Example WITHOUT memory:
        User: "What is hypertension?"
        AI:   "Hypertension is high blood pressure..."  (good!)
        User: "What tests are needed for it?"
        AI:   "Could you clarify what 'it' refers to?"  (bad — lost context!)

    Example WITH memory:
        User: "What is hypertension?"
        AI:   "Hypertension is high blood pressure..."  (good!)
        User: "What tests are needed for it?"
        AI:   "For hypertension, common tests include..."  (great — remembers!)

THE RAG PIPELINE SO FAR:
    File 1: Basic chains (LCEL)
    File 2: Document loaders (get raw text)
    File 3: Text splitters (chunk into pieces)
    File 4: Embeddings (text -> vectors)
    File 5: Vector stores (store & search vectors)
    File 6: RAG chain (combine retriever + LLM for Q&A)
    File 7: Conversation memory (multi-turn chat) ← YOU ARE HERE

THE PROBLEM THIS FILE SOLVES:
    In a basic RAG chain, the retriever searches for documents based on the
    user's EXACT question. But follow-up questions like "What about its side
    effects?" don't contain enough context for the retriever to find the
    right documents. The word "its" refers to something from a previous turn.

    SOLUTION: Two-step approach:
    1. CONTEXTUALIZE the question — Rewrite "What about its side effects?"
       into "What are the side effects of metformin?" using chat history
    2. REMEMBER the conversation — Store chat history per session so the
       contextualizer has the context it needs

WHAT THIS FILE DOES:
    - Loads vectorstore and builds a RAG chain (same pattern as earlier files)
    - Creates a "contextualize question" chain that rewrites follow-up questions
    - Wraps the RAG chain with RunnableWithMessageHistory for session memory
    - Demonstrates multi-turn conversations with two separate sessions

USAGE:
    # Run standalone to see multi-turn conversation demo:
    python src/7_memory.py

    # Import in other files:
    from seven_memory import get_memory_rag_chain

=============================================================================
"""

import sys
import json
from pathlib import Path

# =============================================================================
# PATH SETUP — So Python can find our config.py
# =============================================================================
# sys.path.insert(0, ...) adds the src/ directory to Python's module search path.
# Path(__file__).resolve().parent gives us the absolute path to the src/ folder.
# This lets us do "from config import ..." even when running from project root.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import llm, embeddings, PATHS


# =============================================================================
# IMPORTS — Everything we need for memory-enabled RAG
# =============================================================================
#
# langchain_community.vectorstores.FAISS:
#   Our vector store from File 5. Stores document embeddings for retrieval.
#
# RecursiveCharacterTextSplitter:
#   Splits documents into chunks (from File 3).
#
# Document:
#   LangChain's standard document class with .page_content and .metadata
#
# ChatPromptTemplate, MessagesPlaceholder:
#   - ChatPromptTemplate: Builds prompts with system/human/ai messages
#   - MessagesPlaceholder: A slot in the template that gets filled with a
#     LIST of messages (used for injecting chat history into the prompt)
#
# StrOutputParser:
#   Extracts the .content string from AIMessage objects.
#
# RunnablePassthrough:
#   Passes data through unchanged — used to wire inputs in LCEL chains.
#
# RunnableWithMessageHistory:
#   THE KEY CLASS in this file! Wraps any Runnable (chain) and automatically:
#   1. Loads chat history for the current session before each call
#   2. Adds the user's input and AI's response to history after each call
#   3. Injects the history into the chain's input
#
# ChatMessageHistory:
#   Simple in-memory storage for chat messages. Stores messages as a Python
#   list — fast but lost when the program exits. Perfect for demos/testing.
#
# create_stuff_documents_chain:
#   Helper that creates a chain to "stuff" (insert) retrieved documents
#   into a prompt. "Stuff" means concatenate all docs into the context.
#
# create_retrieval_chain:
#   Helper that chains a retriever + a question-answering chain together.
#   It runs the retriever, passes docs to the QA chain, and returns the answer.
#
# create_history_aware_retriever:
#   Creates a retriever that first rewrites the user's question using chat
#   history (to resolve references like "it", "that", "the drug"), then
#   searches the vectorstore with the rewritten question.
# =============================================================================

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever


# =============================================================================
# CONVERSATION MEMORY — OLD WAY vs NEW WAY
# =============================================================================
#
# LangChain's approach to memory has changed dramatically. The OLD way used
# dedicated Memory classes that were tightly coupled to specific chain types.
# The NEW way uses a composable Runnable-based approach that works with ANY
# chain.
#
# Let's look at both so you understand what you'll see in older tutorials
# and StackOverflow answers, and why the new approach is better.
#
# =============================================================================
# OLD WAY (DEPRECATED as of LangChain 0.3+) — Memory Classes
# =============================================================================
#
# These classes were part of langchain.memory and are now DEPRECATED.
# You'll see them in many tutorials written before 2024. DO NOT use them
# in new code — use RunnableWithMessageHistory instead.
#
# The old classes had a fundamental design flaw: they were stateful objects
# that modified themselves as a side effect of being called. This made them
# hard to test, hard to serialize, and incompatible with async/streaming.
#
# -----------------------------------------------------------------------------
# OLD Way 1: ConversationBufferMemory — Store ALL messages
# -----------------------------------------------------------------------------
# Keeps every single message in memory. Simple but grows without bound.
# If a conversation has 100 turns, ALL 100 turns are sent to the LLM every
# time, which wastes tokens and can exceed the context window.
#
# CODE EXAMPLE (deprecated — don't use in new code):
#
#   from langchain.memory import ConversationBufferMemory
#   from langchain.chains import ConversationChain
#
#   # Create memory that stores all messages
#   memory = ConversationBufferMemory(
#       return_messages=True,  # Return as Message objects (not strings)
#       memory_key="history"   # Key name in the chain's input dict
#   )
#
#   # Create a conversation chain with memory
#   chain = ConversationChain(
#       llm=llm,
#       memory=memory,
#       verbose=True  # Print prompts for debugging
#   )
#
#   # Each call automatically loads history, adds new messages, saves
#   chain.invoke({"input": "What is diabetes?"})
#   chain.invoke({"input": "What tests diagnose it?"})  # "it" = diabetes
#
#   # Memory now contains both turns:
#   print(memory.buffer_as_messages)
#   # [HumanMessage("What is diabetes?"),
#   #  AIMessage("Diabetes is..."),
#   #  HumanMessage("What tests diagnose it?"),
#   #  AIMessage("Tests for diabetes include...")]
#
# PROBLEM: After 50 turns, you're sending 50 Q&A pairs (~25,000 tokens)
#          to the LLM every single time. Expensive and slow!
#
# -----------------------------------------------------------------------------
# OLD Way 2: ConversationBufferWindowMemory — Keep last N turns
# -----------------------------------------------------------------------------
# Like ConversationBufferMemory but with a sliding window. Only keeps the
# last k turns (exchanges), dropping older ones. A simple way to control
# memory size, but you lose important early context.
#
# CODE EXAMPLE (deprecated — don't use in new code):
#
#   from langchain.memory import ConversationBufferWindowMemory
#
#   memory = ConversationBufferWindowMemory(
#       k=5,                    # Keep only last 5 turns (10 messages)
#       return_messages=True,
#       memory_key="history"
#   )
#
#   # After 10 turns, only turns 6-10 remain in memory.
#   # Turns 1-5 are permanently lost — even if turn 1 established
#   # the entire topic of conversation!
#
# PROBLEM: Loses context. If turn 1 is "Let's discuss diabetes" and you're
#          on turn 7 with k=5, the LLM doesn't know the topic anymore.
#
# -----------------------------------------------------------------------------
# OLD Way 3: ConversationSummaryMemory — Summarize old messages
# -----------------------------------------------------------------------------
# Instead of keeping all messages or dropping them, this summarizes the
# conversation so far. Uses the LLM itself to create the summary.
# Keeps a running summary that gets updated after each turn.
#
# CODE EXAMPLE (deprecated — don't use in new code):
#
#   from langchain.memory import ConversationSummaryMemory
#
#   memory = ConversationSummaryMemory(
#       llm=llm,                # Uses the LLM to generate summaries!
#       return_messages=True,
#       memory_key="history"
#   )
#
#   # After many turns, instead of keeping all messages, it stores:
#   # "The user asked about diabetes symptoms, diagnosis tests, and
#   #  treatment options. The AI explained that diabetes symptoms include
#   #  frequent urination, excessive thirst, and unexplained weight loss.
#   #  Diagnosis involves HbA1c and fasting glucose tests."
#
# PROS: Compact — conversation of 100 turns becomes ~200 tokens.
# CONS: Uses an extra LLM call per turn (to update the summary).
#       Summary can lose important details (numbers, specific drug names).
#       Slow — doubles your LLM calls.
#
# -----------------------------------------------------------------------------
# OLD Way 4: ConversationTokenBufferMemory — Keep last N tokens
# -----------------------------------------------------------------------------
# Like the window memory, but instead of counting turns, it counts tokens.
# Drops the oldest messages when total tokens exceed max_token_limit.
# More precise than k-window because long and short turns are handled fairly.
#
# CODE EXAMPLE (deprecated — don't use in new code):
#
#   from langchain.memory import ConversationTokenBufferMemory
#
#   memory = ConversationTokenBufferMemory(
#       llm=llm,                 # Needed to count tokens (uses model's tokenizer)
#       max_token_limit=2000,    # Keep at most 2000 tokens of history
#       return_messages=True,
#       memory_key="history"
#   )
#
#   # Keeps as many recent messages as fit in 2000 tokens.
#   # More precise than k-window: if one turn is very long (500 tokens),
#   # fewer total turns are kept. If turns are short (50 tokens each),
#   # more turns are kept. Adapts to actual conversation length.
#
# PROBLEM: Same as window — still drops old context. Just measures more
#          precisely what to drop.
#
# =============================================================================
# WHY THE OLD WAY WAS DEPRECATED
# =============================================================================
#
# The old Memory classes had several fundamental issues:
#
# 1. STATEFUL SIDE EFFECTS: Memory objects modified themselves when called.
#    This made them unpredictable in async code, streaming, and testing.
#    You couldn't call the same chain twice in parallel without race conditions.
#
# 2. TIGHTLY COUPLED: Each Memory class only worked with specific chain types
#    (ConversationChain, LLMChain, etc.). You couldn't easily use them with
#    custom LCEL chains, which is now the standard way to build in LangChain.
#
# 3. NO SESSION MANAGEMENT: The old classes stored one conversation. If you
#    wanted multiple users or sessions, you had to manage that yourself
#    (create separate Memory objects, route by session ID, etc.).
#
# 4. NOT SERIALIZABLE: Hard to save/load memory state, which matters for
#    production applications where the server might restart.
#
# =============================================================================
# NEW WAY (CHOSEN): RunnableWithMessageHistory
# =============================================================================
#
# The modern approach is RunnableWithMessageHistory. It's a wrapper that
# takes ANY Runnable (chain) and adds memory to it. Here's how it works:
#
# ARCHITECTURE:
#
#   User sends message with session_id
#        |
#        v
#   ┌─────────────────────────────────────────────┐
#   │         RunnableWithMessageHistory            │
#   │                                               │
#   │  1. Look up ChatMessageHistory for session_id │
#   │  2. Load past messages from that history      │
#   │  3. Inject them into the chain's input        │
#   │  4. Run the wrapped chain (your RAG chain)    │
#   │  5. Save user input + AI output to history    │
#   └─────────────────────────────────────────────┘
#        |
#        v
#   Response (with history updated)
#
# KEY ADVANTAGES OVER OLD WAY:
#
#   1. COMPOSABLE: Works with ANY chain — LCEL pipes, retrieval chains,
#      agent chains, custom chains. Just wrap it.
#
#   2. SESSION-AWARE: Built-in session management via session_id.
#      Multiple users can chat simultaneously without interference.
#
#   3. STATELESS CHAIN: The chain itself is stateless. The history is
#      external (stored in the history backend). This makes the chain
#      safe for async, streaming, and parallel execution.
#
#   4. PLUGGABLE BACKENDS: Swap the storage backend without changing
#      the chain. In-memory for dev, Redis for prod, SQL for analytics.
#
# =============================================================================
# STORAGE BACKENDS — Where Chat History Lives
# =============================================================================
#
# RunnableWithMessageHistory doesn't store messages itself — it delegates
# to a ChatMessageHistory backend. You choose the backend based on your needs.
#
# ┌─────────────────────────────────┬──────────────────────────────────────────┐
# │ Backend                         │ Description                              │
# ├─────────────────────────────────┼──────────────────────────────────────────┤
# │ ChatMessageHistory (chosen)     │ In-memory Python list. Fast, simple.     │
# │                                 │ Lost when program exits. Great for       │
# │                                 │ demos, testing, and prototyping.         │
# ├─────────────────────────────────┼──────────────────────────────────────────┤
# │ RedisChatMessageHistory         │ Stores in Redis (in-memory database).    │
# │                                 │ Fast reads/writes, auto-expiry (TTL).   │
# │                                 │ Great for production chat apps.          │
# │                                 │ pip install langchain-community redis    │
# │                                 │                                          │
# │  CODE:                          │                                          │
# │  from langchain_community       │                                          │
# │    .chat_message_histories      │                                          │
# │    import RedisChatMessageHistory│                                          │
# │                                 │                                          │
# │  history = RedisChatMessageHistory(                                        │
# │      session_id="user_123",     │                                          │
# │      url="redis://localhost:6379"│                                         │
# │  )                              │                                          │
# ├─────────────────────────────────┼──────────────────────────────────────────┤
# │ SQLChatMessageHistory           │ Stores in SQL database (PostgreSQL,      │
# │                                 │ SQLite, MySQL). Persistent, queryable.   │
# │                                 │ Great if you already have a SQL DB.      │
# │                                 │ pip install langchain-community sqlalchemy│
# │                                 │                                          │
# │  CODE:                          │                                          │
# │  from langchain_community       │                                          │
# │    .chat_message_histories      │                                          │
# │    import SQLChatMessageHistory  │                                          │
# │                                 │                                          │
# │  history = SQLChatMessageHistory(│                                          │
# │      session_id="user_123",     │                                          │
# │      connection="sqlite:///chat.db"│                                       │
# │  )                              │                                          │
# ├─────────────────────────────────┼──────────────────────────────────────────┤
# │ FileChatMessageHistory          │ Stores in a local JSON file. Simple      │
# │                                 │ persistence without a database. Good     │
# │                                 │ for single-user CLI apps.                │
# │                                 │                                          │
# │  CODE:                          │                                          │
# │  from langchain_community       │                                          │
# │    .chat_message_histories      │                                          │
# │    import FileChatMessageHistory │                                          │
# │                                 │                                          │
# │  history = FileChatMessageHistory(│                                         │
# │      file_path="chat_history.json"│                                        │
# │  )                              │                                          │
# └─────────────────────────────────┴──────────────────────────────────────────┘
#
# WHY WE CHOSE ChatMessageHistory (in-memory):
#   - Zero setup — no Redis server, no database, no files
#   - Perfect for learning and prototyping
#   - Fast — just a Python list in RAM
#   - Easy to inspect (print the messages list directly)
#
#   For production (e.g., VaidyaBarta), you'd swap to Redis or SQL:
#     - Redis: if you need fast access + auto-expiry (sessions that timeout)
#     - SQL: if you want to query/analyze chat history with SQL
#     - File: if you want simple persistence for a single-user CLI app
#
# =============================================================================


# =============================================================================
# STEP 1: LOAD OR BUILD THE VECTORSTORE
# =============================================================================
# Same pattern as File 5 (5_vector_store.py):
#   - Try to load a saved FAISS index from disk (fast, ~1 second)
#   - If not found, build from scratch (slower, loads JSON → splits → embeds)
#
# We wrap this in a function so it can be called by get_memory_rag_chain()
# and also by the __main__ block below.
# =============================================================================

def _load_or_build_vectorstore():
    """
    Load the FAISS vectorstore from disk, or build it if it doesn't exist.

    Returns:
        FAISS: A ready-to-use vectorstore.
    """
    vectorstore_path = PATHS["vectorstore"]
    index_file = vectorstore_path / "index.faiss"

    if index_file.exists():
        # Fast path: load pre-built index from disk (~1 second)
        print("Loading existing FAISS index from disk...")
        vectorstore = FAISS.load_local(
            folder_path=str(vectorstore_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,  # Required for pickle files we trust
        )
        print("FAISS index loaded successfully!")
        return vectorstore

    # Slow path: build from scratch (load JSON → split → embed → save)
    print("No existing index found. Building from scratch...")

    # --- Load documents from knowledge base JSON ---
    knowledge_base_path = PATHS["knowledge_base"]
    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {knowledge_base_path}\n"
            f"Run this first: python scripts/prepare_data.py"
        )

    with open(knowledge_base_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    documents = [
        Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {})
        )
        for item in raw_data
    ]
    print(f"Loaded {len(documents)} documents from knowledge base")

    # --- Split into chunks ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    # --- Build FAISS index ---
    print(f"Embedding {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    # --- Save for next time ---
    vectorstore_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(vectorstore_path))
    print(f"Saved FAISS index to: {vectorstore_path}")

    return vectorstore


# =============================================================================
# STEP 2: THE CONTEXTUALIZE-QUESTION PATTERN
# =============================================================================
#
# THIS IS THE MOST IMPORTANT CONCEPT IN MULTI-TURN RAG.
#
# THE PROBLEM:
#   In a multi-turn conversation, follow-up questions often contain pronouns
#   or references that only make sense in context:
#
#     Turn 1: User asks "What is metformin?"
#     Turn 2: User asks "What about its side effects?"
#
#   If we send "What about its side effects?" directly to the retriever,
#   it will search the vectorstore for documents about "its side effects"
#   — which is too vague! The retriever doesn't know "its" = "metformin".
#
# THE SOLUTION:
#   Before searching, we use the LLM to REWRITE the follow-up question
#   into a standalone question that includes all necessary context:
#
#     "What about its side effects?"
#         ↓ (contextualize with chat history)
#     "What are the side effects of metformin?"
#
#   Now the retriever can find relevant documents about metformin side effects!
#
# HOW IT WORKS (step by step):
#
#   1. We create a "contextualize question" prompt that tells the LLM:
#      "Given the chat history and the latest question, rewrite the question
#       so it can be understood WITHOUT the chat history."
#
#   2. We chain this prompt with the LLM to create a "question rewriter"
#
#   3. We use create_history_aware_retriever() which:
#      - If there IS chat history: rewrites the question, then retrieves
#      - If there is NO history: uses the question as-is (no rewriting needed)
#
# WHY NOT JUST SEND THE WHOLE CHAT HISTORY TO THE RETRIEVER?
#   Because the retriever uses embedding-based search. Embedding a long
#   conversation (multiple Q&A turns) gives a muddled vector that doesn't
#   match any specific topic well. A single, clear question gives a focused
#   vector that finds precisely relevant documents.
#
# =============================================================================

# The prompt that tells the LLM HOW to rewrite follow-up questions.
# MessagesPlaceholder("chat_history") is where the actual conversation
# history gets injected at runtime.
CONTEXTUALIZE_QUESTION_PROMPT = ChatPromptTemplate.from_messages([
    # System message: instructions for the LLM on what to do
    (
        "system",
        "Given a chat history and the latest user question which might "
        "reference context in the chat history, formulate a standalone "
        "question which can be understood without the chat history. "
        "Do NOT answer the question, just reformulate it if needed and "
        "otherwise return it as is."
    ),
    # Placeholder: the actual chat history messages get inserted here
    # This is a list of HumanMessage/AIMessage objects from past turns
    MessagesPlaceholder("chat_history"),
    # The latest user question
    ("human", "{input}"),
])

# Example of how the contextualize chain transforms questions:
#
#   Chat History:
#     Human: "What is metformin?"
#     AI:    "Metformin is a first-line medication for type 2 diabetes..."
#
#   Latest Question: "What about its side effects?"
#
#   Contextualized: "What are the side effects of metformin?"
#
# The LLM sees the chat history, understands "its" refers to "metformin",
# and rewrites the question to be self-contained.


# =============================================================================
# STEP 3: THE QA (QUESTION-ANSWERING) PROMPT
# =============================================================================
# This prompt tells the LLM how to answer questions using retrieved context.
# It's the same kind of RAG prompt from a typical RAG chain, but with an
# added MessagesPlaceholder for chat history so the LLM can reference
# previous turns when composing its answer.
#
# The {context} variable is filled with retrieved document chunks.
# The {input} variable is the user's (possibly rewritten) question.
# The chat_history placeholder is filled with past messages.
# =============================================================================

QA_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful medical assistant. Use the following retrieved "
        "context to answer the user's question. If the context doesn't "
        "contain enough information, say so honestly. Keep answers clear, "
        "accurate, and concise.\n\n"
        "Context:\n{context}"
    ),
    # Chat history — so the LLM can maintain conversational tone
    # and reference things mentioned in previous turns
    MessagesPlaceholder("chat_history"),
    # The user's current question
    ("human", "{input}"),
])


# =============================================================================
# STEP 4: IN-MEMORY SESSION STORE
# =============================================================================
# This dictionary maps session_id (string) → ChatMessageHistory (object).
# Each session has its own independent chat history.
#
# Why a dictionary?
#   - Simple: just session_store["user_123"] to get/create a history
#   - Session isolation: user A's conversation doesn't leak into user B's
#   - Easy to inspect: print(session_store) to see all active sessions
#
# In production, you'd replace this with Redis/SQL (see storage backends above).
# The beauty of RunnableWithMessageHistory is that you ONLY change the
# get_session_history function — the rest of the code stays identical.
# =============================================================================

# Global dictionary: session_id -> ChatMessageHistory
# Each ChatMessageHistory is a simple list of Message objects in memory
session_store = {}


def get_session_history(session_id: str) -> ChatMessageHistory:
    """
    Look up or create a ChatMessageHistory for the given session.

    This function is called by RunnableWithMessageHistory every time the
    chain is invoked. It receives the session_id from the chain's config
    and returns the appropriate ChatMessageHistory object.

    How it works:
        1. Check if session_id exists in our dictionary
        2. If yes: return the existing history (with all past messages)
        3. If no: create a new empty history and store it

    Args:
        session_id (str): Unique identifier for this conversation session.
            Could be a user ID, a thread ID, or any unique string.

    Returns:
        ChatMessageHistory: The chat history for this session.
    """
    if session_id not in session_store:
        # First time seeing this session — create a fresh history
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]


# =============================================================================
# STEP 5: BUILD THE MEMORY-ENABLED RAG CHAIN
# =============================================================================
#
# This is where everything comes together. We build the chain in layers:
#
# LAYER 1: History-Aware Retriever
#   Takes the user's question + chat history, rewrites the question if needed,
#   then searches the vectorstore with the rewritten question.
#
#   Flow: (question + history) → contextualize → rewritten question → retriever → docs
#
# LAYER 2: QA Chain (Stuff Documents)
#   Takes the retrieved documents + question + history, and generates an answer.
#   "Stuff" means all documents are concatenated and "stuffed" into the prompt.
#
#   Flow: (docs + question + history) → prompt → LLM → answer
#
# LAYER 3: Retrieval Chain
#   Combines Layer 1 and Layer 2 into a single chain:
#   question → [retrieve docs] → [generate answer] → response
#
# LAYER 4: RunnableWithMessageHistory
#   Wraps Layer 3 with session-based memory. Automatically loads/saves
#   chat history for each session_id.
#
#   ┌───────────────────────────────────────────────────────────┐
#   │              RunnableWithMessageHistory                     │
#   │                                                             │
#   │  ┌─────────────────────────────────────────────────────┐   │
#   │  │              Retrieval Chain                          │   │
#   │  │                                                       │   │
#   │  │  ┌────────────────────┐    ┌─────────────────────┐   │   │
#   │  │  │ History-Aware      │    │ QA Chain             │   │   │
#   │  │  │ Retriever          │───>│ (stuff docs + LLM)   │   │   │
#   │  │  │ (rewrite + search) │    │                      │   │   │
#   │  │  └────────────────────┘    └─────────────────────┘   │   │
#   │  └─────────────────────────────────────────────────────┘   │
#   │                                                             │
#   │  + session_store (loads/saves chat history per session)     │
#   └───────────────────────────────────────────────────────────┘
#
# =============================================================================

def get_memory_rag_chain():
    """
    Build and return a RAG chain with conversation memory.

    This function:
    1. Loads/builds the FAISS vectorstore
    2. Creates a history-aware retriever (rewrites follow-up questions)
    3. Creates a QA chain (generates answers from retrieved documents)
    4. Combines them into a retrieval chain
    5. Wraps with RunnableWithMessageHistory for session-based memory

    Returns:
        RunnableWithMessageHistory: A chain that can be invoked with:
            chain.invoke(
                {"input": "your question"},
                config={"configurable": {"session_id": "some_session_id"}}
            )

    The returned dict has keys:
        - "input": the original question
        - "chat_history": list of past messages
        - "context": retrieved documents
        - "answer": the LLM's answer
    """

    # -------------------------------------------------------------------------
    # LAYER 1: Build the history-aware retriever
    # -------------------------------------------------------------------------
    # This retriever is smart: if there's chat history, it rewrites the
    # question to be standalone before searching. If there's no history
    # (first message in a conversation), it uses the question as-is.
    #
    # Under the hood, create_history_aware_retriever does:
    #   if chat_history:
    #       rewritten = contextualize_prompt | llm | StrOutputParser
    #       docs = retriever.invoke(rewritten)
    #   else:
    #       docs = retriever.invoke(original_question)
    # -------------------------------------------------------------------------

    vectorstore = _load_or_build_vectorstore()

    # Create a retriever from the vectorstore
    # k=4 means return the top 4 most similar document chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Create the history-aware retriever
    # This chains: (question + history) → rewrite question → search vectorstore
    history_aware_retriever = create_history_aware_retriever(
        llm=llm,                                          # LLM for rewriting questions
        retriever=retriever,                               # Base retriever to search
        prompt=CONTEXTUALIZE_QUESTION_PROMPT,              # How to rewrite questions
    )

    # -------------------------------------------------------------------------
    # LAYER 2: Build the QA chain
    # -------------------------------------------------------------------------
    # create_stuff_documents_chain creates a chain that:
    #   1. Takes a list of Documents and formats them as a string
    #   2. "Stuffs" (inserts) that string into the prompt's {context} variable
    #   3. Sends the filled prompt to the LLM
    #   4. Returns the LLM's response
    #
    # "Stuff" is one of several document combination strategies:
    #   - stuff: Concatenate all docs into one prompt (simple, works for < ~10 docs)
    #   - map_reduce: Summarize each doc, then combine summaries (for many docs)
    #   - refine: Process docs one by one, refining the answer each time
    #   - map_rerank: Score each doc's answer, return the highest-scoring one
    #
    # We use "stuff" because we only retrieve 4 small chunks (~500 chars each),
    # which easily fits in the LLM's context window.
    # -------------------------------------------------------------------------

    qa_chain = create_stuff_documents_chain(
        llm=llm,       # LLM for generating the answer
        prompt=QA_PROMPT  # Prompt template with {context}, chat_history, {input}
    )

    # -------------------------------------------------------------------------
    # LAYER 3: Combine retriever + QA chain into a retrieval chain
    # -------------------------------------------------------------------------
    # create_retrieval_chain wires them together:
    #   input → history_aware_retriever → docs → qa_chain → answer
    #
    # The output is a dict with keys: "input", "chat_history", "context", "answer"
    # -------------------------------------------------------------------------

    rag_chain = create_retrieval_chain(
        retriever=history_aware_retriever,  # Fetches relevant documents
        combine_docs_chain=qa_chain          # Generates answer from documents
    )

    # -------------------------------------------------------------------------
    # LAYER 4: Wrap with RunnableWithMessageHistory
    # -------------------------------------------------------------------------
    # This is the magic layer that adds memory. It wraps the rag_chain and:
    #
    #   BEFORE each call:
    #     1. Reads session_id from config["configurable"]["session_id"]
    #     2. Calls get_session_history(session_id) to get the ChatMessageHistory
    #     3. Injects the messages into the chain's input under "chat_history" key
    #
    #   AFTER each call:
    #     4. Adds the user's input as a HumanMessage to the history
    #     5. Adds the AI's response as an AIMessage to the history
    #
    # Parameters explained:
    #   runnable: The chain to wrap (our rag_chain)
    #   get_session_history: Function that returns ChatMessageHistory for a session_id
    #   input_messages_key: Which key in the input dict contains the user's message
    #     → "input" because our chain expects {"input": "user question"}
    #   history_messages_key: Which key the history should be injected as
    #     → "chat_history" because our prompts use MessagesPlaceholder("chat_history")
    #   output_messages_key: Which key in the output dict contains the AI's answer
    #     → "answer" because create_retrieval_chain outputs {"answer": "..."}
    # -------------------------------------------------------------------------

    memory_rag_chain = RunnableWithMessageHistory(
        runnable=rag_chain,
        get_session_history=get_session_history,
        input_messages_key="input",           # Key for user's question in input dict
        history_messages_key="chat_history",  # Key to inject history into the chain
        output_messages_key="answer",         # Key for AI's answer in output dict
    )

    return memory_rag_chain


# =============================================================================
# MAIN — Multi-Turn Conversation Demo
# =============================================================================
# Demonstrates:
#   1. A 3-turn conversation about hypertension (follow-up questions work!)
#   2. Inspecting the chat history after the conversation
#   3. A separate session to show session isolation
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  7. Conversation Memory — Multi-Turn RAG Demo")
    print("=" * 70)

    # =========================================================================
    # BUILD THE MEMORY-ENABLED RAG CHAIN
    # =========================================================================
    # This loads the vectorstore and wires up all the layers:
    # retriever → contextualizer → QA chain → memory wrapper
    # =========================================================================

    print("\nBuilding memory-enabled RAG chain...")
    chain = get_memory_rag_chain()
    print("Chain ready!\n")

    # =========================================================================
    # SESSION 1: Multi-Turn Conversation About Hypertension
    # =========================================================================
    # We use session_id="hypertension_session" to group these turns together.
    # The config dict is how RunnableWithMessageHistory knows WHICH session
    # to load/save history for.
    #
    # Notice how Turn 2 says "for it" and Turn 3 doesn't mention hypertension
    # at all — the contextualizer rewrites these using chat history!
    #
    #   Turn 1: "What is hypertension?"
    #           → Standalone question, no rewriting needed
    #
    #   Turn 2: "What tests are needed for it?"
    #           → Rewritten to: "What tests are needed for hypertension?"
    #
    #   Turn 3: "What medications are commonly prescribed?"
    #           → Rewritten to: "What medications are commonly prescribed for hypertension?"
    # =========================================================================

    SESSION_1_ID = "hypertension_session"
    session_1_config = {"configurable": {"session_id": SESSION_1_ID}}

    # The three turns of conversation — each builds on the previous
    session_1_questions = [
        "What is hypertension?",
        "What tests are needed for it?",
        "What medications are commonly prescribed?",
    ]

    print("=" * 70)
    print(f"  Session 1: \"{SESSION_1_ID}\"")
    print("  Topic: Hypertension (3-turn conversation)")
    print("=" * 70)

    for turn_num, question in enumerate(session_1_questions, 1):
        print(f"\n{'─' * 70}")
        print(f"  Turn {turn_num}")
        print(f"{'─' * 70}")
        print(f"  User: {question}")

        # Invoke the chain with the question AND the session config.
        # RunnableWithMessageHistory will:
        #   1. Load chat history for "hypertension_session"
        #   2. Pass it to the chain along with the question
        #   3. After getting the answer, save this turn to history
        response = chain.invoke(
            {"input": question},       # The user's question
            config=session_1_config    # Which session to use
        )

        # response is a dict with keys: "input", "chat_history", "context", "answer"
        print(f"\n  AI: {response['answer']}")

        # Show how many documents were retrieved for this question
        num_docs = len(response.get("context", []))
        print(f"\n  [Retrieved {num_docs} document chunks for this answer]")

    # =========================================================================
    # INSPECT CHAT HISTORY — See what's stored in memory
    # =========================================================================
    # After 3 turns, the session's ChatMessageHistory should contain 6 messages:
    #   HumanMessage("What is hypertension?")
    #   AIMessage("Hypertension is...")
    #   HumanMessage("What tests are needed for it?")
    #   AIMessage("Tests for hypertension include...")
    #   HumanMessage("What medications are commonly prescribed?")
    #   AIMessage("Common medications for hypertension...")
    #
    # Each HumanMessage + AIMessage pair represents one turn.
    # =========================================================================

    print("\n" + "=" * 70)
    print(f"  Chat History for Session: \"{SESSION_1_ID}\"")
    print("=" * 70)

    # Access the session's history from our global store
    session_1_history = session_store[SESSION_1_ID]

    # .messages is a list of BaseMessage objects (HumanMessage, AIMessage)
    for i, message in enumerate(session_1_history.messages):
        # type(message).__name__ gives "HumanMessage" or "AIMessage"
        msg_type = type(message).__name__

        # Truncate long messages for clean display
        content_preview = message.content[:120].replace("\n", " ")
        if len(message.content) > 120:
            content_preview += "..."

        print(f"\n  [{i+1}] {msg_type}:")
        print(f"      {content_preview}")

    print(f"\n  Total messages in session: {len(session_1_history.messages)}")

    # =========================================================================
    # SESSION 2: A Different Conversation (Session Isolation Demo)
    # =========================================================================
    # This demonstrates that different session_ids have INDEPENDENT histories.
    # Session 2 knows nothing about the hypertension conversation in Session 1.
    #
    # This is crucial for multi-user applications: each user gets their own
    # isolated conversation history, identified by their session_id.
    # =========================================================================

    SESSION_2_ID = "diabetes_session"
    session_2_config = {"configurable": {"session_id": SESSION_2_ID}}

    print("\n" + "=" * 70)
    print(f"  Session 2: \"{SESSION_2_ID}\" (separate session)")
    print("  Demonstrating session isolation — no knowledge of Session 1")
    print("=" * 70)

    # Ask a question in a completely new session
    question = "What are the common symptoms of diabetes?"
    print(f"\n{'─' * 70}")
    print(f"  User: {question}")

    response = chain.invoke(
        {"input": question},
        config=session_2_config
    )

    print(f"\n  AI: {response['answer']}")

    # =========================================================================
    # VERIFY SESSION ISOLATION
    # =========================================================================
    # Show that Session 1 still has 6 messages (3 turns × 2 messages each)
    # and Session 2 has only 2 messages (1 turn × 2 messages).
    # They don't interfere with each other.
    # =========================================================================

    print("\n" + "=" * 70)
    print("  Session Isolation Verification")
    print("=" * 70)

    for sid, label in [(SESSION_1_ID, "Session 1"), (SESSION_2_ID, "Session 2")]:
        history = session_store[sid]
        print(f"\n  {label} (\"{sid}\"):")
        print(f"    Messages stored: {len(history.messages)}")
        # Show just the human messages (questions) for a compact summary
        human_msgs = [
            m.content[:80] for m in history.messages
            if type(m).__name__ == "HumanMessage"
        ]
        for q_num, q_text in enumerate(human_msgs, 1):
            print(f"    Turn {q_num}: \"{q_text}\"")

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print(f"""
  What we built:
    - A RAG chain with CONVERSATION MEMORY (multi-turn support)
    - A contextualize-question chain that rewrites follow-up questions
    - Session-based history using RunnableWithMessageHistory

  Key components:
    1. History-Aware Retriever: Rewrites "What about its side effects?"
       into "What are the side effects of metformin?" before searching
    2. QA Chain: Generates answers using retrieved docs + chat history
    3. RunnableWithMessageHistory: Manages per-session chat memory
    4. ChatMessageHistory: In-memory storage (dict of session_id -> history)

  How memory works (per call):
    1. Load chat history for the session_id
    2. Inject history into the chain's input
    3. Rewrite the question using history (if needed)
    4. Retrieve relevant documents with rewritten question
    5. Generate answer using docs + history + question
    6. Save this turn (user input + AI answer) to history

  Sessions demonstrated:
    - "{SESSION_1_ID}": 3 turns about hypertension (follow-ups worked!)
    - "{SESSION_2_ID}": 1 turn about diabetes (independent history)

  To use in your own code:
    from seven_memory import get_memory_rag_chain
    chain = get_memory_rag_chain()
    response = chain.invoke(
        {{"input": "your question"}},
        config={{"configurable": {{"session_id": "unique_id"}}}}
    )
    print(response["answer"])

  Next steps for production:
    - Swap ChatMessageHistory for RedisChatMessageHistory (persistent, fast)
    - Add token-based trimming to prevent history from exceeding context window
    - Add session expiry (auto-delete old sessions)
""")
