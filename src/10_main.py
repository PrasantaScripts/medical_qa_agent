"""
=============================================================================
10. MAIN — Interactive Terminal Application for the Medical RAG Agent
=============================================================================

PURPOSE:
    This is the CAPSTONE file — the interactive terminal application that brings
    every concept from Files 1-9 together into a working Medical RAG Agent.

    When you run this file, you get a terminal-based medical Q&A assistant
    that can:
    - Search a FAISS vector store of medical knowledge (RAG — File 5, 6)
    - Look up symptoms, diagnoses, and medical tests (Custom Tools — File 8)
    - Remember conversation context within a session (Memory — File 7)
    - Decide WHICH tool to use for each question (Agent — File 9)

HOW EVERY FILE CONNECTS — THE FULL ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────────────┐
    │                    10_main.py (THIS FILE)                          │
    │         Interactive Terminal Loop + Session Management             │
    │                                                                     │
    │  User types a question                                             │
    │       │                                                             │
    │       ▼                                                             │
    │  ┌──────────────────────────────────────────────────────────────┐  │
    │  │  RunnableWithMessageHistory (File 7)                        │  │
    │  │  Wraps the agent with per-session chat memory               │  │
    │  │  ┌────────────────────────────────────────────────────────┐ │  │
    │  │  │  AgentExecutor (File 9)                                │ │  │
    │  │  │  Orchestrates: thinks → picks tool → calls → responds  │ │  │
    │  │  │  ┌──────────────────────────────────────────────────┐  │ │  │
    │  │  │  │  create_tool_calling_agent (File 9)              │  │ │  │
    │  │  │  │  LLM + Prompt + Tool Bindings                    │  │ │  │
    │  │  │  │  Uses: ChatGroq (config.py / File 1)             │  │ │  │
    │  │  │  │  Uses: ChatPromptTemplate (File 1)               │  │ │  │
    │  │  │  └──────────────────────────────────────────────────┘  │ │  │
    │  │  │                                                        │ │  │
    │  │  │  TOOLS AVAILABLE:                                      │ │  │
    │  │  │  ┌──────────────────────────────────────────────────┐  │ │  │
    │  │  │  │ 1. search_medical_knowledge (RAG)                │  │ │  │
    │  │  │  │    FAISS vectorstore (File 5)                    │  │ │  │
    │  │  │  │    + RAG chain (File 6)                          │  │ │  │
    │  │  │  │    + Embeddings (File 4 / config.py)             │  │ │  │
    │  │  │  │    + Text Splitter (File 3)                      │  │ │  │
    │  │  │  │    + Document Loader (File 2)                    │  │ │  │
    │  │  │  ├──────────────────────────────────────────────────┤  │ │  │
    │  │  │  │ 2. search_symptoms (File 8)                      │  │ │  │
    │  │  │  │    Fuzzy search over chief_complaints.json       │  │ │  │
    │  │  │  ├──────────────────────────────────────────────────┤  │ │  │
    │  │  │  │ 3. lookup_medical_test (File 8)                  │  │ │  │
    │  │  │  │    Fuzzy search over medical_tests_list.json     │  │ │  │
    │  │  │  ├──────────────────────────────────────────────────┤  │ │  │
    │  │  │  │ 4. get_diagnosis_info (File 8)                   │  │ │  │
    │  │  │  │    Fuzzy search over diagnosis.json              │  │ │  │
    │  │  │  └──────────────────────────────────────────────────┘  │ │  │
    │  │  └────────────────────────────────────────────────────────┘ │  │
    │  └──────────────────────────────────────────────────────────────┘  │
    │       │                                                             │
    │       ▼                                                             │
    │  Response displayed with ANSI colors + tool usage info             │
    └─────────────────────────────────────────────────────────────────────┘

DATA FLOW FOR A SINGLE QUESTION:
    1. User types: "What are the symptoms of diabetes?"
    2. RunnableWithMessageHistory loads/creates session history
    3. AgentExecutor sends question + history to the LLM
    4. LLM THINKS: "I should search the medical knowledge base"
    5. LLM CALLS: search_medical_knowledge("diabetes symptoms")
    6. Tool runs: FAISS retriever → gets top 4 chunks → RAG chain → answer
    7. AgentExecutor receives tool result, sends it back to LLM
    8. LLM RESPONDS: Synthesizes tool result into a human-friendly answer
    9. RunnableWithMessageHistory saves the exchange to session history
   10. Terminal displays the answer with color formatting

RUN:
    python src/10_main.py

=============================================================================
"""


# =============================================================================
# IMPORTS — Standard Library
# =============================================================================
# sys:     For path manipulation and exit
# uuid:    For generating unique session IDs (UUID4 = random, no collisions)
# json:    For loading our raw medical data files
# time:    For rate limit retry delays
# pathlib: For cross-platform file path handling
# =============================================================================

import sys
import uuid
import json
import time
import threading
from pathlib import Path


# =============================================================================
# PATH SETUP — So Python can find our config.py
# =============================================================================
# Same trick as every other file in this project. We add the src/ directory
# to Python's module search path so "from config import ..." works.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import llm, embeddings, PATHS

# =============================================================================
# IMPORTS — Query Logger (Pipeline Observability)
# =============================================================================
# QueryTracer:           LangChain callback handler that captures every event
#                        (LLM calls, tool runs, retrievals, tokens, timings)
# display_query_log:     Renders captured data as a pretty terminal log
# format_compact_summary: One-line summary for non-debug mode
# FileLogger:            Writes structured JSON logs to logs/ directory
#
# See query_logger.py for full documentation on how callbacks work.
# =============================================================================
from query_logger import QueryTracer, display_query_log, format_compact_summary, FileLogger


# =============================================================================
# IMPORTS — LangChain Components
# =============================================================================
# These are the building blocks from Files 1-9, assembled here for the final app.
#
# From File 1 (Basic Chain):
#   ChatPromptTemplate    — builds the agent's system prompt + message structure
#   StrOutputParser       — converts LLM output to plain strings (for RAG chain)
#
# From File 2/3 (Document Loader / Text Splitter):
#   Document              — LangChain's standard document class
#   RecursiveCharacterTextSplitter — splits docs into chunks for embedding
#
# From File 5 (Vector Store):
#   FAISS                 — the vector database for semantic search
#
# From File 6 (RAG Chain):
#   RunnablePassthrough   — passes input through unchanged in chain
#
# From File 7 (Memory):
#   ChatMessageHistory         — in-memory chat history store
#   RunnableWithMessageHistory — wraps a chain/agent with automatic history
#   MessagesPlaceholder        — placeholder in prompt for chat history messages
#
# From File 8 (Tools):
#   Tool                  — wraps a Python function as an agent-callable tool
#
# From File 9 (Agent):
#   create_tool_calling_agent — creates an agent that can call tools
#   AgentExecutor             — runs the agent loop (think → act → observe)
# =============================================================================

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool as tool_decorator
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor


# =============================================================================
# ANSI COLOR CONSTANTS — For Terminal UI
# =============================================================================
# ANSI escape codes let you print colored text in the terminal.
# Format: \033[CODEm  where CODE is a color number.
#
# How it works:
#   print(f"{GREEN}This is green{RESET}")
#   - \033[ starts an ANSI escape sequence
#   - The number (32, 34, etc.) selects the color
#   - m ends the escape sequence
#   - RESET (\033[0m) returns to the default terminal color
#
# If you don't RESET after coloring, ALL subsequent text stays colored!
#
# These codes work on Linux, Mac, and Windows 10+ terminals.
# On older Windows, you might need: import colorama; colorama.init()
# =============================================================================

GREEN  = "\033[32m"     # Success messages, agent responses
BLUE   = "\033[34m"     # System info, headers
YELLOW = "\033[33m"     # Warnings, tool usage info
RED    = "\033[31m"     # Errors, important notices
CYAN   = "\033[36m"     # User prompts, session info
RESET  = "\033[0m"      # Reset to default terminal color
BOLD   = "\033[1m"      # Bold text (combine with colors: f"{BOLD}{RED}bold red{RESET}")


# =============================================================================
# LOADING SPINNER — Visual Feedback During Processing
# =============================================================================
# When the agent is thinking (calling the LLM, searching FAISS, etc.), the user
# sees nothing for 2-10 seconds. A spinner shows the app is working, not frozen.
#
# We use a background thread so the spinner runs WHILE the agent processes.
# threading.Event() is a thread-safe flag:
#   - .set()     → signals the spinner to stop
#   - .is_set()  → checks if stop was signaled
#   - .wait(0.2) → sleeps 0.2s but wakes immediately if .set() is called
# =============================================================================

class LoadingSpinner:
    """
    A simple terminal spinner that runs in a background thread.

    Usage:
        spinner = LoadingSpinner("Thinking")
        spinner.start()
        # ... do slow work ...
        spinner.stop()
    """

    def __init__(self, message="Processing"):
        self.message = message
        self._stop_event = threading.Event()  # Thread-safe stop signal
        self._thread = None

    def _spin(self):
        """Background thread function — prints spinner frames until stopped."""
        # These are Unicode braille characters that create a smooth spinning effect
        # Each frame is printed, then overwritten by \r (carriage return)
        spinner_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        idx = 0
        while not self._stop_event.is_set():
            frame = spinner_chars[idx % len(spinner_chars)]
            # \r returns cursor to line start; end="" prevents newline
            # The spaces after the message overwrite any leftover characters
            print(f"\r{CYAN}  {frame} {self.message}...{RESET}   ", end="", flush=True)
            idx += 1
            # wait() returns True if the event is set (stop requested),
            # or False after the timeout (0.15 seconds — controls spin speed)
            self._stop_event.wait(0.15)

    def start(self):
        """Start the spinner in a background thread."""
        self._stop_event.clear()
        # daemon=True means this thread dies automatically when the main program exits
        # Without daemon=True, the program would hang if you Ctrl+C during spinning
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the spinner and clear the line."""
        self._stop_event.set()
        if self._thread:
            self._thread.join()  # Wait for the thread to finish
        # \r + spaces clears the spinner line, then \r positions cursor at start
        print("\r" + " " * 60 + "\r", end="", flush=True)


# =============================================================================
# GLOBAL STATE — Session management and chat histories
# =============================================================================
# We store chat histories in a dict keyed by session_id (a UUID string).
# Each session gets its own ChatMessageHistory, so starting a "new" session
# gives you a fresh conversation without losing old ones.
#
# In a real web app, you'd store these in a database (Redis, PostgreSQL, etc.)
# instead of an in-memory dict. But for a terminal app, a dict is perfect.
# =============================================================================

session_store = {}  # {session_id: ChatMessageHistory}

# =============================================================================
# DEBUG MODE — Toggle verbose pipeline logging
# =============================================================================
# When debug_mode is True:  Full pipeline log displayed after each response
#                           (shows every step, tokens, timings, retrieved docs)
# When debug_mode is False: Only a compact 1-line summary is shown
#                           (e.g., "⚡ 3.4s │ 1,669 tokens │ 2 LLM calls")
#
# Toggle with the "debug" or "verbose" command in the interactive loop.
# File logging (JSON) is ALWAYS active regardless of debug mode.
# =============================================================================

debug_mode = False  # Default: OFF (compact summary only)


def get_session_history(session_id: str) -> ChatMessageHistory:
    """
    Get or create a ChatMessageHistory for the given session ID.

    This function is passed to RunnableWithMessageHistory as a callback.
    Every time the agent processes a message, it calls this function to
    load the conversation history for the current session.

    Args:
        session_id: A UUID string identifying the conversation session.

    Returns:
        ChatMessageHistory: The history object for this session.
    """
    if session_id not in session_store:
        session_store[session_id] = ChatMessageHistory()
    return session_store[session_id]


# =============================================================================
# =============================================================================
#
#              SECTION 1: INITIALIZE ALL COMPONENTS
#
# =============================================================================
# =============================================================================
# This function sets up everything the agent needs:
#   1. Load raw JSON data for the 3 custom tools
#   2. Load or build the FAISS vectorstore
#   3. Create the RAG chain and wrap it as a tool
#   4. Create the 3 custom lookup tools
#   5. Build the agent with create_tool_calling_agent
#   6. Wrap with RunnableWithMessageHistory
#
# WHY REPLICATE SETUP INLINE?
#   Files 5-9 each define their components, but they also have standalone
#   __main__ blocks, print statements, and demos. Importing from them would
#   pull in unwanted side effects. Instead, we replicate the essential setup
#   here — it's cleaner and makes this file self-contained.
#
#   In production, you'd restructure into a proper package with __init__.py
#   exports. But for a learning project, self-contained is clearer.
# =============================================================================


def initialize():
    """
    Initialize all components for the Medical RAG Agent.

    Returns:
        tuple: (agent_with_history, session_id) ready for the main loop.

    Raises:
        FileNotFoundError: If required data files are missing.
        SystemExit: If critical initialization fails.
    """

    print(f"\n{BLUE}{'=' * 60}{RESET}")
    print(f"{BLUE}  Initializing Medical RAG Agent...{RESET}")
    print(f"{BLUE}{'=' * 60}{RESET}")

    # =========================================================================
    # STEP 1: Load Raw JSON Data for Custom Tools
    # =========================================================================
    # These 3 JSON files are simple flat arrays of strings (e.g., ["Fever",
    # "Headache", ...]). The custom tools do fuzzy string matching against
    # them to find relevant medical terms.
    #
    # Why load all 3 here instead of inside each tool function?
    #   - Loading JSON from disk is slow (~10-50ms per file)
    #   - Tools may be called many times per conversation
    #   - Load ONCE at startup, then search the in-memory list each time
    #   This is a common pattern: "pay the cost once, not per-request"
    # =========================================================================

    print(f"\n{CYAN}  [1/5] Loading raw medical data...{RESET}")

    raw_data_path = PATHS["raw_data"]

    # Load chief complaints (symptoms) — e.g., "Chest pain", "Fever", "Headache"
    with open(raw_data_path / "chief_complaints.json", "r", encoding="utf-8") as f:
        chief_complaints = json.load(f)
    print(f"    Loaded {len(chief_complaints)} chief complaints/symptoms")

    # Load diagnoses — e.g., "Diabetes", "Hypertension", "Asthma"
    with open(raw_data_path / "diagnosis.json", "r", encoding="utf-8") as f:
        diagnoses = json.load(f)
    print(f"    Loaded {len(diagnoses)} diagnoses")

    # Load medical tests — e.g., "CBC", "MRI Brain", "Lipid Panel"
    with open(raw_data_path / "medical_tests_list.json", "r", encoding="utf-8") as f:
        medical_tests = json.load(f)
    print(f"    Loaded {len(medical_tests)} medical tests")

    # =========================================================================
    # STEP 2: Load or Build the FAISS Vectorstore
    # =========================================================================
    # The vectorstore is our semantic search engine. It stores embedded chunks
    # of our medical knowledge base and finds the most relevant ones for a query.
    #
    # Building the index takes ~30 seconds (embedding all chunks). Loading a
    # pre-built index takes ~1 second. So we always try to load first.
    #
    # The vectorstore files live in: project_root/vectorstore/
    #   - index.faiss  (binary FAISS index — the vectors)
    #   - index.pkl    (pickled docstore — the original documents)
    # =========================================================================

    print(f"\n{CYAN}  [2/5] Loading FAISS vectorstore...{RESET}")

    vectorstore_path = PATHS["vectorstore"]
    index_file = vectorstore_path / "index.faiss"

    if index_file.exists():
        # Fast path: load pre-built index (~1 second)
        print(f"    Found existing index at: {vectorstore_path}")
        vectorstore = FAISS.load_local(
            folder_path=str(vectorstore_path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,  # Required for pickle loading
        )
        print(f"    Loaded {vectorstore.index.ntotal} vectors ({vectorstore.index.d}D)")
    else:
        # Slow path: build index from scratch (~30 seconds)
        # This happens only on first run or after deleting the vectorstore/ folder
        print(f"    No existing index found. Building from scratch...")
        print(f"    (This takes ~30 seconds on first run)")

        # Load and split the knowledge base documents
        knowledge_base_path = PATHS["knowledge_base"]
        if not knowledge_base_path.exists():
            print(f"\n{RED}  ERROR: Knowledge base not found!{RESET}")
            print(f"  Expected at: {knowledge_base_path}")
            print(f"  Run this first: {BOLD}python scripts/prepare_data.py{RESET}")
            sys.exit(1)

        with open(knowledge_base_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Convert JSON to LangChain Documents (File 2 concept)
        documents = [
            Document(
                page_content=item["page_content"],
                metadata=item.get("metadata", {})
            )
            for item in raw_data
        ]

        # Split into chunks (File 3 concept)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        print(f"    Split {len(documents)} documents into {len(chunks)} chunks")

        # Build FAISS index (File 4 + 5 concept)
        print(f"    Embedding {len(chunks)} chunks...")
        vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

        # Save for next time
        vectorstore_path.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(vectorstore_path))
        print(f"    Saved index to: {vectorstore_path}")
        print(f"    Indexed {vectorstore.index.ntotal} vectors ({vectorstore.index.d}D)")

    # =========================================================================
    # STEP 3: Create the RAG Chain → search_medical_knowledge Tool
    # =========================================================================
    # This is the most important tool. It combines:
    #   - FAISS retriever (semantic search over medical knowledge)
    #   - A prompt that instructs the LLM to answer based on retrieved context
    #   - The LLM itself (ChatGroq)
    #
    # The RAG chain pattern (from File 6):
    #   {"context": retriever, "question": passthrough} | prompt | llm | parser
    #
    # We then wrap this chain as a Tool so the agent can call it.
    # =========================================================================

    print(f"\n{CYAN}  [3/5] Creating RAG chain (search_medical_knowledge tool)...{RESET}")

    # Create a retriever from the vectorstore
    # search_type="similarity" returns the k most semantically similar chunks
    # k=4 means we fetch the top 4 relevant chunks as context for the LLM
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Helper function to format retrieved documents into a single string
    # The LLM receives this as the {context} in its prompt
    def format_docs(docs):
        """Join multiple document chunks into a single context string."""
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    # The RAG prompt — instructs the LLM to answer using the provided context
    # -------------------------------------------------------------------------
    # KEY LESSON: Prompt engineering makes or breaks RAG quality.
    #
    # BAD prompt:  "Answer ONLY from context" → LLM says "not found" for anything
    #              not literally in the text, even if the context is highly relevant.
    # GOOD prompt: "Use the context as your primary source, supplement with your
    #              medical knowledge" → LLM gives rich answers grounded in context.
    #
    # The "consult a doctor" reminder should be a FOOTER, not the main response.
    # If it's too prominent, the LLM learns to just say that and nothing else.
    # -------------------------------------------------------------------------
    rag_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a medical knowledge assistant for VaidyaBarta. "
            "Use the following context from our medical knowledge base as your "
            "PRIMARY source to answer the question. Provide a detailed, helpful, "
            "and well-structured response including symptoms, tests, treatments, "
            "or other relevant medical information from the context.\n\n"
            "If the context is relevant but incomplete, supplement with your "
            "general medical knowledge. Always be specific and informative.\n\n"
            "End your response with a brief note to consult a healthcare "
            "professional for personalized advice.\n\n"
            "Context:\n{context}"
        ),
        ("human", "{question}"),
    ])

    # Build the RAG chain using LCEL (File 1 + File 6 concepts)
    # The dict at the front runs retriever and passthrough IN PARALLEL:
    #   "context": retriever fetches docs → format_docs joins them into a string
    #   "question": RunnablePassthrough passes the input string through unchanged
    # Then the prompt fills in {context} and {question}, sends to LLM, parses output
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    # Wrap the RAG chain as a tool the agent can call
    # Using @tool decorator for proper schema generation (Groq requires it)
    @tool_decorator
    def search_medical_knowledge(query: str) -> str:
        """Search the VaidyaBarta medical knowledge base for information about
        diseases, conditions, symptoms, treatments, medications, and general
        medical knowledge. Use this for ANY medical question that requires
        detailed, contextual information."""
        return rag_chain.invoke(query)

    print(f"    RAG chain ready (retriever k=4, similarity search)")

    # =========================================================================
    # STEP 4: Create 3 Custom Lookup Tools
    # =========================================================================
    # These tools do fuzzy string matching against our raw JSON data.
    # "Fuzzy" means they find partial matches, not just exact matches:
    #   query="diabetes" matches "Diabetes", "Diabetes Mellitus", "Type 2 Diabetes"
    #
    # Why have these SEPARATE from the RAG tool?
    #   - RAG is great for detailed knowledge (paragraphs of text)
    #   - These are great for quick lookups (lists of matching terms)
    #   - The agent picks the right tool based on the question type
    #   - e.g., "list symptoms starting with A" → search_symptoms (fast list)
    #         "explain diabetes in detail" → search_medical_knowledge (RAG)
    # =========================================================================

    print(f"\n{CYAN}  [4/5] Creating custom lookup tools...{RESET}")

    # --- Tool 1: search_symptoms ---
    # Searches chief_complaints.json for matching symptoms/complaints
    @tool_decorator
    def search_symptoms(query: str) -> str:
        """Search for symptoms and chief complaints in the VaidyaBarta database.
        Use this when the user asks about specific symptoms, wants to know
        what symptoms exist for a body area, or needs a list of symptom names.
        Input should be a symptom keyword like 'headache', 'chest', 'fever'."""
        query_lower = query.lower()
        matches = [item for item in chief_complaints if query_lower in item.lower()]
        if matches:
            result = matches[:20]
            return (
                f"Found {len(matches)} symptoms matching '{query}'"
                f"{' (showing first 20)' if len(matches) > 20 else ''}:\n"
                + "\n".join(f"  - {item}" for item in result)
            )
        return f"No symptoms found matching '{query}'. Try a broader search term."

    # --- Tool 2: lookup_medical_test ---
    # Searches medical_tests_list.json for matching medical tests
    @tool_decorator
    def lookup_medical_test(query: str) -> str:
        """Look up medical tests and diagnostic procedures in the VaidyaBarta
        database. Use this when the user asks about specific tests, lab work,
        imaging studies, or diagnostic procedures.
        Input should be a test keyword like 'blood', 'MRI', 'cholesterol'."""
        query_lower = query.lower()
        matches = [item for item in medical_tests if query_lower in item.lower()]
        if matches:
            result = matches[:20]
            return (
                f"Found {len(matches)} medical tests matching '{query}'"
                f"{' (showing first 20)' if len(matches) > 20 else ''}:\n"
                + "\n".join(f"  - {item}" for item in result)
            )
        return f"No medical tests found matching '{query}'. Try a broader search term."

    # --- Tool 3: get_diagnosis_info ---
    # Searches diagnosis.json for matching diagnoses/conditions
    @tool_decorator
    def get_diagnosis_info(query: str) -> str:
        """Look up diagnoses and medical conditions in the VaidyaBarta database.
        Use this when the user asks about specific diseases, conditions, or
        wants to know what diagnoses exist for a category.
        Input should be a condition keyword like 'diabetes', 'heart', 'cancer'."""
        query_lower = query.lower()
        matches = [item for item in diagnoses if query_lower in item.lower()]
        if matches:
            result = matches[:20]
            return (
                f"Found {len(matches)} diagnoses matching '{query}'"
                f"{' (showing first 20)' if len(matches) > 20 else ''}:\n"
                + "\n".join(f"  - {item}" for item in result)
            )
        return f"No diagnoses found matching '{query}'. Try a broader search term."

    # Collect all 4 tools into a list
    tools = [search_medical_knowledge, search_symptoms, lookup_medical_test, get_diagnosis_info]

    print(f"    Created {len(tools)} tools:")
    for tool in tools:
        print(f"      - {tool.name}")

    # =========================================================================
    # STEP 5: Create the Agent + AgentExecutor
    # =========================================================================
    # The AGENT is the "brain" — it decides which tools to use and how.
    # The EXECUTOR runs the agent in a loop:
    #   1. Agent THINKS about the question
    #   2. Agent DECIDES to call a tool (or respond directly)
    #   3. Executor CALLS the tool and gets the result
    #   4. Agent OBSERVES the result and decides next step
    #   5. Repeat until the agent has enough info to answer
    #
    # create_tool_calling_agent uses the LLM's native tool-calling API
    # (Groq/Llama 3.3 supports function calling natively). This is more
    # reliable than the older "ReAct" style where the LLM had to output
    # specially formatted text to call tools.
    # =========================================================================

    print(f"\n{CYAN}  [5/5] Creating agent with tool calling...{RESET}")

    # The agent's system prompt — this shapes how it behaves
    # MessagesPlaceholder("chat_history") is where previous messages go (File 7)
    # MessagesPlaceholder("agent_scratchpad") is where tool call/result pairs go
    # -------------------------------------------------------------------------
    # AGENT PROMPT — The most critical part of the entire application.
    #
    # LESSON: The system prompt controls the agent's personality and behavior.
    # Common mistakes:
    #   1. Over-emphasizing caution → agent just says "consult a doctor"
    #   2. Not telling the agent to USE tool results → it calls tools but ignores them
    #   3. Not limiting tool calls → agent loops calling the same tool repeatedly
    #
    # Our prompt explicitly says: "ALWAYS include the specific information from
    # tool results" — this forces the LLM to synthesize tool data into its answer.
    # -------------------------------------------------------------------------
    agent_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a knowledgeable medical assistant for the VaidyaBarta application. "
            "You provide detailed, educational medical information to help users "
            "understand health topics.\n\n"
            "TOOLS AVAILABLE:\n"
            "- search_medical_knowledge: Search the medical knowledge base for detailed "
            "information about diseases, symptoms, tests, and treatments. Use this FIRST "
            "for most medical questions.\n"
            "- search_symptoms: Look up symptom names in the database. Use for listing "
            "specific symptom matches.\n"
            "- lookup_medical_test: Look up medical test names. Use for finding specific tests.\n"
            "- get_diagnosis_info: Look up diagnosis names. Use for finding specific conditions.\n\n"
            "IMPORTANT RULES:\n"
            "1. When you receive results from a tool, you MUST use that information in "
            "your response. Give a detailed, structured answer based on the tool results.\n"
            "2. Do NOT just say 'consult a doctor' as your entire response. Provide the "
            "medical information FIRST, then add a brief reminder to consult a professional "
            "at the END of your response.\n"
            "3. Use only 1-2 tool calls per question. Do NOT call the same tool multiple "
            "times with different phrasings — one good query is enough.\n"
            "4. If a tool returns no results, use your general medical knowledge to answer.\n"
            "5. Structure responses with bullet points, numbered lists, or bold headers "
            "for readability."
        ),
        # This placeholder is filled by RunnableWithMessageHistory with past messages
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        # This placeholder is filled by the agent with its internal reasoning
        # (tool calls, tool results, intermediate thoughts)
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # Create the agent — binds the tools to the LLM so it knows what's available
    agent = create_tool_calling_agent(llm, tools, agent_prompt)

    # Create the executor — runs the agent loop with error handling
    # verbose=False because we handle our own output formatting
    # handle_parsing_errors=True prevents crashes on malformed tool calls
    # return_intermediate_steps=True so we can show which tools were used
    #
    # handle_parsing_errors can also be a STRING — when the LLM generates
    # a malformed tool call, this string is fed back to the LLM as the
    # "observation" so it can recover and try a different approach.
    # This is much better than True (which just shows a generic error).
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        handle_parsing_errors=(
            "Tool call failed. Respond directly to the user's question using "
            "your medical knowledge. Do NOT try calling tools again."
        ),
        return_intermediate_steps=True,  # We display tool usage from these steps
        max_iterations=8,  # Safety limit: prevent infinite tool-calling loops
    )

    # =========================================================================
    # STEP 6: Wrap with RunnableWithMessageHistory
    # =========================================================================
    # This wrapper automatically:
    #   1. Loads chat history for the current session (via get_session_history)
    #   2. Injects it into the prompt's "chat_history" placeholder
    #   3. After the agent responds, saves both the user message and AI response
    #      to the session history
    #
    # The result: the agent "remembers" what you've talked about in this session.
    # Start a new session (with a new UUID) → fresh memory.
    # =========================================================================

    agent_with_history = RunnableWithMessageHistory(
        agent_executor,
        get_session_history,
        input_messages_key="input",            # Which key in the input dict is the user's message
        history_messages_key="chat_history",    # Which placeholder in the prompt gets the history
    )

    # Generate a unique session ID for this conversation
    session_id = str(uuid.uuid4())

    print(f"\n{GREEN}  Initialization complete!{RESET}")
    print(f"  Session ID: {CYAN}{session_id}{RESET}")

    return agent_with_history, session_id


# =============================================================================
# =============================================================================
#
#              SECTION 2: WELCOME BANNER AND HELP TEXT
#
# =============================================================================
# =============================================================================


def print_welcome_banner():
    """
    Display the welcome banner with ASCII art and medical disclaimer.

    This is the first thing the user sees when the app starts.
    The disclaimer is important — this is NOT a substitute for real medical advice.
    """
    # \033[2J\033[H clears the terminal screen (optional, uncomment if desired)
    # print("\033[2J\033[H", end="")

    print(f"""
{BOLD}{BLUE}{'=' * 65}{RESET}
{BOLD}{BLUE}
    ╔╦╗┌─┐┌┬┐┬┌─┐┌─┐┬    ╦═╗╔═╗╔═╗  ╔═╗┌─┐┌─┐┌┐┌┌┬┐
    ║║║├┤  ││││  ├─┤│    ╠╦╝╠═╣║ ╦  ╠═╣│ ┬├┤ │││ │
    ╩ ╩└─┘─┴┘┴└─┘┴ ┴┴─┘  ╩╚═╩ ╩╚═╝  ╩ ╩└─┘└─┘┘└┘ ┴
{RESET}
{BOLD}{BLUE}    VaidyaBarta Medical Knowledge Assistant{RESET}
{BLUE}{'=' * 65}{RESET}

{YELLOW}{BOLD}  MEDICAL DISCLAIMER:{RESET}
{YELLOW}  This AI assistant provides EDUCATIONAL medical information only.
  It is NOT a substitute for professional medical advice, diagnosis,
  or treatment. Always consult a qualified healthcare provider for
  any medical concerns or before making health decisions.{RESET}

{CYAN}  Powered by:{RESET}
    LLM:        Groq (Llama 3.3 70B)
    Embeddings: HuggingFace all-MiniLM-L6-v2
    VectorDB:   FAISS (local)
    Framework:  LangChain

{CYAN}  Type {BOLD}'help'{RESET}{CYAN} for available commands.{RESET}
{BLUE}{'=' * 65}{RESET}
""")


def print_help():
    """Display available commands."""
    print(f"""
{BLUE}{'─' * 50}{RESET}
{BOLD}  Available Commands:{RESET}
{BLUE}{'─' * 50}{RESET}
  {CYAN}help{RESET}      Show this help message
  {CYAN}new{RESET}       Start a new conversation session
  {CYAN}history{RESET}   Show chat history for current session
  {CYAN}debug{RESET}     Toggle verbose pipeline logging ON/OFF
  {CYAN}logs{RESET}      Show the current log file path
  {CYAN}quit{RESET}      Exit the application (also: {CYAN}exit{RESET})
{BLUE}{'─' * 50}{RESET}

{BOLD}  Debug Mode:{RESET}
  When ON:  Full pipeline log after each response
            (steps, tokens, timings, retrieved docs)
  When OFF: Compact 1-line summary only
            (⚡ 3.4s │ 1,669 tokens │ 2 LLM calls)
  JSON file logging is ALWAYS active.

{BOLD}  Example Questions:{RESET}
  - "What are the symptoms of diabetes?"
  - "Which tests are used to diagnose heart disease?"
  - "Tell me about hypertension treatment"
  - "What symptoms are related to chest pain?"
  - "List medical tests for liver function"
""")


# =============================================================================
# =============================================================================
#
#              SECTION 3: DISPLAYING TOOL USAGE AND RESPONSES
#
# =============================================================================
# =============================================================================


def display_tool_usage(intermediate_steps):
    """
    Parse and display which tools the agent used to answer the question.

    The agent's intermediate_steps is a list of (AgentAction, result) tuples.
    Each AgentAction has:
      .tool       — name of the tool called (e.g., "search_medical_knowledge")
      .tool_input — the query/input passed to the tool
      .log        — the LLM's reasoning text (if available)

    This gives the user transparency into HOW the agent arrived at its answer.

    Args:
        intermediate_steps: List of (AgentAction, str) tuples from AgentExecutor.
    """
    if not intermediate_steps:
        # The agent answered directly without using any tools
        print(f"  {YELLOW}Tools used: None (answered from general knowledge){RESET}")
        return

    print(f"  {YELLOW}Tools used:{RESET}")
    for i, (action, result) in enumerate(intermediate_steps, 1):
        tool_name = action.tool
        # Truncate long tool inputs for display
        tool_input = str(action.tool_input)
        if len(tool_input) > 80:
            tool_input = tool_input[:77] + "..."
        print(f"    {YELLOW}{i}. {tool_name}({tool_input}){RESET}")


def display_response(result):
    """
    Display the agent's response with formatting.

    The result dict from AgentExecutor contains:
      - "output": The agent's final text response (str)
      - "intermediate_steps": List of (AgentAction, result) tool call records

    Args:
        result: Dict returned by the agent executor.
    """
    # Show which tools were used (transparency)
    intermediate_steps = result.get("intermediate_steps", [])
    display_tool_usage(intermediate_steps)

    # Show the actual response
    output = result.get("output", "No response generated.")
    print(f"\n{GREEN}{BOLD}  Assistant:{RESET}")
    # Indent each line of the response for visual clarity
    for line in output.split("\n"):
        print(f"  {GREEN}{line}{RESET}")
    print()


# =============================================================================
# =============================================================================
#
#              SECTION 4: GROQ FREE TIER ERROR HANDLING
#
# =============================================================================
# =============================================================================
# Groq's free tier has rate limits:
#   - 30 requests per minute
#   - 14,400 requests per day
#   - ~6,000 tokens per minute (varies by model)
#
# When you exceed these limits, the API returns HTTP 429 (Too Many Requests).
# Instead of crashing, we catch the error and retry after a short wait.
#
# We also handle token limit errors (when a question + context is too long
# for the model's context window). These can't be retried — we just show
# a friendly error message.
# =============================================================================


def invoke_agent_with_retry(agent_with_history, user_input, session_id, max_retries=2, tracer=None):
    """
    Invoke the agent with automatic retry for Groq rate limit errors.

    Groq returns HTTP 429 when you exceed the free tier rate limit.
    This function catches that error, waits, and retries.

    Args:
        agent_with_history: The RunnableWithMessageHistory-wrapped agent.
        user_input: The user's question string.
        session_id: The current session UUID string.
        max_retries: Number of times to retry on rate limit (default: 2).
        tracer: Optional QueryTracer callback handler for pipeline observability.
                When provided, it's passed via config["callbacks"] so LangChain
                propagates it to ALL sub-components (agent, tools, retriever, LLM).

    Returns:
        dict: The agent's result dict (with "output" and "intermediate_steps").

    Raises:
        Exception: If a non-retryable error occurs, or retries are exhausted.
    """
    for attempt in range(max_retries + 1):
        try:
            # Build the config dict with session info and optional callbacks
            # ---------------------------------------------------------------
            # LangChain's config system propagates callbacks automatically:
            #   config={"callbacks": [tracer]}
            # This single line gives the tracer visibility into EVERYTHING:
            #   - AgentExecutor decisions
            #   - Every tool call (search_medical_knowledge, search_symptoms, etc.)
            #   - FAISS retriever searches (inside the RAG tool)
            #   - Every LLM invocation (agent + RAG chain + final response)
            # No changes needed to the agent, tools, or chain setup!
            # ---------------------------------------------------------------
            config = {"configurable": {"session_id": session_id}}
            if tracer:
                config["callbacks"] = [tracer]

            result = agent_with_history.invoke(
                {"input": user_input},
                config=config,
            )
            return result

        except Exception as e:
            error_str = str(e)

            # -----------------------------------------------------------------
            # CASE 1: Rate Limit Error (HTTP 429)
            # -----------------------------------------------------------------
            # Groq returns 429 when you've sent too many requests.
            # The error usually includes a "retry-after" or "try again in Xs" hint.
            # We wait and retry — usually 10-30 seconds is enough.
            # -----------------------------------------------------------------
            if "429" in error_str or "rate_limit" in error_str.lower() or "Rate limit" in error_str:
                if attempt < max_retries:
                    # Try to extract wait time from error message
                    wait_time = 15  # Default wait time in seconds
                    # Some Groq errors say "try again in 12.34s"
                    import re
                    time_match = re.search(r"try again in (\d+\.?\d*)s", error_str, re.IGNORECASE)
                    if time_match:
                        wait_time = int(float(time_match.group(1))) + 1

                    print(f"\n{YELLOW}  Rate limit hit (Groq free tier).{RESET}")
                    print(f"{YELLOW}  Waiting {wait_time} seconds before retry "
                          f"(attempt {attempt + 1}/{max_retries})...{RESET}")

                    # Countdown timer so the user knows it's working
                    for remaining in range(wait_time, 0, -1):
                        print(f"\r{YELLOW}  Retrying in {remaining}s...{RESET}   ", end="", flush=True)
                        time.sleep(1)
                    print("\r" + " " * 40 + "\r", end="", flush=True)
                    continue  # Retry the request
                else:
                    print(f"\n{RED}  Rate limit exceeded. Please wait a minute and try again.{RESET}")
                    print(f"  {RED}Groq free tier allows ~30 requests per minute.{RESET}")
                    return None

            # -----------------------------------------------------------------
            # CASE 2: Token Limit / Context Length Error
            # -----------------------------------------------------------------
            # The combined length of system prompt + history + context + question
            # exceeded the model's context window. Can't retry — need shorter input.
            # -----------------------------------------------------------------
            elif "token" in error_str.lower() and ("limit" in error_str.lower() or "exceed" in error_str.lower()):
                print(f"\n{RED}  Token limit exceeded!{RESET}")
                print(f"  {RED}The question + context is too long for the model.{RESET}")
                print(f"  {YELLOW}Try:{RESET}")
                print(f"    - Ask a shorter or more specific question")
                print(f"    - Start a new session ({CYAN}new{RESET}) to clear chat history")
                return None

            # -----------------------------------------------------------------
            # CASE 3: Groq Tool Calling Failure
            # -----------------------------------------------------------------
            # Groq/Llama sometimes fails to generate valid tool call JSON.
            # Error: "Failed to call a function. Please adjust your prompt."
            # Retrying usually doesn't help — the model keeps making the same
            # mistake. Instead, fall back to a direct LLM call without tools.
            # -----------------------------------------------------------------
            elif "failed to call a function" in error_str.lower() or "failed_generation" in error_str.lower():
                print(f"\n{YELLOW}  Tool calling failed — answering directly...{RESET}")
                try:
                    # Fall back: ask the LLM directly without the agent/tools
                    direct_response = llm.invoke(
                        f"You are a medical assistant for VaidyaBarta. "
                        f"Answer this medical question helpfully and accurately. "
                        f"If unsure, say so. Remind the user to consult a doctor.\n\n"
                        f"Question: {user_input}"
                    )
                    return {
                        "output": direct_response.content,
                        "intermediate_steps": [],
                    }
                except Exception:
                    return None

            # -----------------------------------------------------------------
            # CASE 4: Any Other Error
            # -----------------------------------------------------------------
            # Unexpected errors (network issues, API changes, etc.)
            # Print the error and continue — don't crash the interactive loop.
            # -----------------------------------------------------------------
            else:
                print(f"\n{RED}  Error: {error_str[:200]}{RESET}")
                if attempt < max_retries:
                    print(f"  {YELLOW}Retrying...{RESET}")
                    time.sleep(2)
                    continue
                return None

    return None


# =============================================================================
# =============================================================================
#
#              SECTION 5: CHAT HISTORY DISPLAY
#
# =============================================================================
# =============================================================================


def show_chat_history(session_id):
    """
    Display the chat history for the current session.

    Each message in the history is either a HumanMessage (user) or
    AIMessage (assistant). We color-code them for easy reading.

    Args:
        session_id: The current session UUID string.
    """
    if session_id not in session_store:
        print(f"\n{YELLOW}  No chat history for this session yet.{RESET}\n")
        return

    history = session_store[session_id]
    messages = history.messages

    if not messages:
        print(f"\n{YELLOW}  No chat history for this session yet.{RESET}\n")
        return

    print(f"\n{BLUE}{'=' * 60}{RESET}")
    print(f"{BLUE}  Chat History — Session {session_id[:8]}...{RESET}")
    print(f"{BLUE}{'=' * 60}{RESET}")

    for i, msg in enumerate(messages):
        # LangChain messages have a .type property: "human" or "ai"
        if msg.type == "human":
            print(f"\n  {CYAN}{BOLD}You:{RESET} {msg.content}")
        elif msg.type == "ai":
            # Truncate long AI responses in history view
            content = msg.content
            if len(content) > 300:
                content = content[:297] + "..."
            print(f"  {GREEN}{BOLD}Assistant:{RESET} {content}")

    print(f"\n{BLUE}{'=' * 60}{RESET}")
    print(f"  {len(messages)} messages in this session\n")


# =============================================================================
# =============================================================================
#
#              SECTION 6: THE MAIN INTERACTIVE LOOP
#
# =============================================================================
# =============================================================================
# This is the heart of the application — a REPL (Read-Eval-Print Loop):
#   1. READ:  Get user input from the terminal
#   2. EVAL:  Send it through the agent pipeline
#   3. PRINT: Display the formatted response
#   4. LOOP:  Go back to step 1
#
# Commands ("quit", "new", "history", "help") are handled before the agent
# is called, so they're instant — no LLM needed for simple commands.
# =============================================================================


def main_loop(agent_with_history, session_id):
    """
    Run the interactive Q&A loop.

    This function loops forever until the user types "quit" or "exit".
    Each iteration:
      1. Prompts the user for input
      2. Checks if it's a command (quit/new/history/help/debug/logs)
      3. If not a command, sends it to the agent WITH a QueryTracer
      4. Displays the response with tool usage info
      5. Shows either a full pipeline log (debug ON) or compact summary (debug OFF)
      6. Always logs to a JSON file via FileLogger

    Args:
        agent_with_history: The RunnableWithMessageHistory-wrapped agent.
        session_id: The initial session UUID string (may change on "new" command).

    Returns:
        None (exits via "quit"/"exit" command or KeyboardInterrupt).
    """

    # We use `global` to read/write the module-level debug_mode flag.
    # This is the simplest approach for a single-file interactive app.
    # In a larger codebase, you'd use a config object or dataclass instead.
    global debug_mode

    current_session_id = session_id

    # =========================================================================
    # Initialize the FileLogger for this session
    # =========================================================================
    # FileLogger writes structured JSON logs to logs/session_{id}_{date}.jsonl.
    # It's created once per session and reused for every query in that session.
    # When the user types "new" to start a fresh session, we create a new logger.
    # =========================================================================
    file_logger = FileLogger(session_id=current_session_id)

    while True:
        try:
            # =================================================================
            # READ — Get user input
            # =================================================================
            # input() blocks until the user presses Enter
            # .strip() removes leading/trailing whitespace
            # The try/except catches Ctrl+D (EOFError) which means "end of input"
            # =================================================================
            try:
                user_input = input(f"\n{CYAN}{BOLD}  You: {RESET}").strip()
            except EOFError:
                # Ctrl+D on Unix / Ctrl+Z+Enter on Windows
                print(f"\n{BLUE}  Goodbye! Stay healthy.{RESET}\n")
                break

            # Skip empty input (user just pressed Enter)
            if not user_input:
                continue

            # =================================================================
            # COMMAND HANDLING — Check for special commands before calling agent
            # =================================================================

            command = user_input.lower()

            # --- quit / exit ---
            if command in ("quit", "exit"):
                print(f"\n{BLUE}  Goodbye! Stay healthy.{RESET}")
                print(f"  {BLUE}Remember: Always consult a healthcare professional ")
                print(f"  for medical decisions.{RESET}\n")
                break

            # --- new (start fresh session) ---
            if command == "new":
                current_session_id = str(uuid.uuid4())
                # Create a NEW FileLogger for the new session
                file_logger = FileLogger(session_id=current_session_id)
                print(f"\n{GREEN}  New session started!{RESET}")
                print(f"  Session ID: {CYAN}{current_session_id[:8]}...{RESET}")
                print(f"  {YELLOW}Chat history cleared. Starting fresh conversation.{RESET}\n")
                continue

            # --- history (show conversation so far) ---
            if command == "history":
                show_chat_history(current_session_id)
                continue

            # --- help ---
            if command == "help":
                print_help()
                continue

            # --- debug / verbose (toggle pipeline logging) ---
            # ---------------------------------------------------------------
            # Toggles the global debug_mode flag ON/OFF.
            # When ON:  display_query_log(tracer) shows every pipeline step
            # When OFF: format_compact_summary(tracer) shows a 1-line summary
            # File logging is always active regardless of this toggle.
            # ---------------------------------------------------------------
            if command in ("debug", "verbose"):
                debug_mode = not debug_mode
                status = f"{GREEN}ON{RESET}" if debug_mode else f"{YELLOW}OFF{RESET}"
                print(f"\n  Debug mode: {BOLD}{status}{RESET}")
                if debug_mode:
                    print(f"  {GREEN}Full pipeline log will be shown after each response.{RESET}")
                else:
                    print(f"  {YELLOW}Compact summary only. Use 'debug' to see full logs.{RESET}")
                print()
                continue

            # --- logs (show log file path) ---
            if command == "logs":
                print(f"\n  {CYAN}Log file: {BOLD}{file_logger.log_file_path}{RESET}")
                if file_logger.log_file.exists():
                    # Show file size for context
                    size_bytes = file_logger.log_file.stat().st_size
                    if size_bytes < 1024:
                        size_str = f"{size_bytes} bytes"
                    else:
                        size_str = f"{size_bytes / 1024:.1f} KB"
                    print(f"  {CYAN}File size: {size_str}{RESET}")
                else:
                    print(f"  {YELLOW}(File will be created after your first query){RESET}")
                print()
                continue

            # =================================================================
            # EVAL — Send the question to the agent WITH a QueryTracer
            # =================================================================
            # 1. Create a FRESH QueryTracer for this query (one per query!)
            # 2. Start the loading spinner
            # 3. Pass the tracer to invoke_agent_with_retry
            # 4. Stop the spinner
            #
            # The tracer is passed via config={"callbacks": [tracer]}.
            # LangChain propagates it to every sub-component automatically.
            # After the query, the tracer contains all captured pipeline data.
            # =================================================================

            # Create a fresh tracer for THIS query
            # (Each query gets its own tracer so data doesn't mix between queries)
            tracer = QueryTracer()

            spinner = LoadingSpinner("Thinking")
            spinner.start()

            try:
                result = invoke_agent_with_retry(
                    agent_with_history,
                    user_input,
                    current_session_id,
                    tracer=tracer,  # ← Pass the tracer for full pipeline visibility
                )
            finally:
                # Always stop the spinner, even if an error occurred
                spinner.stop()

            # =================================================================
            # PRINT — Display the formatted response
            # =================================================================

            if result is not None:
                display_response(result)

                # =============================================================
                # OBSERVABILITY — Show pipeline log or compact summary
                # =============================================================
                # This is where the magic happens: after every response,
                # the user gets visibility into what the agent did.
                #
                # debug_mode ON  → Full pipeline log (steps, tokens, docs)
                # debug_mode OFF → Compact 1-line summary
                # =============================================================
                if debug_mode:
                    display_query_log(tracer)
                else:
                    print(format_compact_summary(tracer))

                # =============================================================
                # FILE LOGGING — Always active, regardless of debug mode
                # =============================================================
                # Every query gets logged to a .jsonl file for later analysis.
                # This means even if you didn't have debug mode on, you can
                # always go back and inspect what happened.
                # =============================================================
                response_text = result.get("output", "")
                file_logger.log_query(
                    query=user_input,
                    response=response_text,
                    tracer=tracer,
                )
            else:
                # invoke_agent_with_retry returned None — error was already printed
                print(f"  {YELLOW}Try rephrasing your question, or type 'help'.{RESET}\n")

                # Log the failed query too (with whatever the tracer captured)
                file_logger.log_query(
                    query=user_input,
                    response="[ERROR: No response]",
                    tracer=tracer,
                )

        except KeyboardInterrupt:
            # Ctrl+C during input or processing — don't crash, just prompt again
            print(f"\n{YELLOW}  (Interrupted — type 'quit' to exit){RESET}")
            continue


# =============================================================================
# =============================================================================
#
#              SECTION 7: ENTRY POINT — main()
#
# =============================================================================
# =============================================================================


def main():
    """
    Main entry point: welcome → initialize → interactive loop.

    This function orchestrates the full application lifecycle:
      1. Display the welcome banner
      2. Initialize all components (LLM, vectorstore, tools, agent)
      3. Run the interactive Q&A loop
      4. Handle errors and exit gracefully

    Errors are caught at the top level so the user always gets a helpful
    message instead of a raw Python traceback.
    """

    # Show the welcome banner first (instant — no initialization needed)
    print_welcome_banner()

    try:
        # Initialize all components (may take 10-30 seconds on first run)
        agent_with_history, session_id = initialize()

        # Run the interactive loop (blocks until user quits)
        main_loop(agent_with_history, session_id)

    except FileNotFoundError as e:
        # Missing data file — give the user clear instructions
        print(f"\n{RED}  File not found: {e}{RESET}")
        print(f"  {YELLOW}Make sure you've run:{RESET}")
        print(f"    {BOLD}python scripts/prepare_data.py{RESET}")
        print(f"  {YELLOW}This creates the knowledge base from raw medical data.{RESET}\n")
        sys.exit(1)

    except KeyboardInterrupt:
        # Ctrl+C during initialization (before the loop starts)
        print(f"\n\n{BLUE}  Interrupted during startup. Goodbye!{RESET}\n")
        sys.exit(0)

    except Exception as e:
        # Catch-all for unexpected errors
        # In development, you might want to see the full traceback:
        #   import traceback; traceback.print_exc()
        print(f"\n{RED}  Unexpected error: {e}{RESET}")
        print(f"  {YELLOW}If this persists, check:{RESET}")
        print(f"    1. Your GROQ_API_KEY in .env is valid")
        print(f"    2. You have internet access (for Groq API)")
        print(f"    3. Required packages are installed (pip install -r requirements.txt)")

        # Print traceback for debugging (comment out in production)
        import traceback
        print(f"\n{RED}  Full traceback:{RESET}")
        traceback.print_exc()
        sys.exit(1)


# =============================================================================
# =============================================================================
#
#              SECTION 8: __name__ == "__main__" GUARD
#
# =============================================================================
# =============================================================================
# This is the standard Python entry point guard.
#
# When you run: python src/10_main.py
#   Python sets __name__ = "__main__" for this file → the block executes.
#
# When you import: from ten_main import initialize
#   __name__ = "ten_main" → the block does NOT execute.
#
# This lets other files import functions from this file without triggering
# the interactive loop. Useful for testing or building a web API wrapper.
#
# PRE-FLIGHT CHECKS:
#   Before starting the app, we verify that critical files exist.
#   This gives early, clear error messages instead of cryptic failures
#   deep inside the initialization process.
# =============================================================================

if __name__ == "__main__":

    # =========================================================================
    # Pre-flight Check 1: Does the medical knowledge base exist?
    # =========================================================================
    # The knowledge base is created by scripts/prepare_data.py from the raw
    # JSON files. Without it, the FAISS vectorstore can't be built and the
    # RAG tool won't work.
    # =========================================================================

    knowledge_base_path = PATHS["knowledge_base"]
    if not knowledge_base_path.exists():
        print(f"\n{RED}{BOLD}  Medical knowledge base not found!{RESET}")
        print(f"  Expected at: {knowledge_base_path}")
        print(f"\n  {YELLOW}Please run the data preparation script first:{RESET}")
        print(f"  {BOLD}  python scripts/prepare_data.py{RESET}")
        print(f"\n  {YELLOW}This transforms the raw JSON data into a rich knowledge base")
        print(f"  that the RAG agent can search through.{RESET}\n")
        sys.exit(1)

    # =========================================================================
    # Pre-flight Check 2: Does the FAISS index exist?
    # =========================================================================
    # If the vectorstore hasn't been built yet, let the user know it will
    # be created automatically (takes ~30 seconds on first run).
    # =========================================================================

    vectorstore_path = PATHS["vectorstore"]
    index_file = vectorstore_path / "index.faiss"
    if not index_file.exists():
        print(f"\n{YELLOW}  FAISS vector index not found at: {vectorstore_path}{RESET}")
        print(f"  {YELLOW}It will be built automatically on first run (~30 seconds).{RESET}")
        print(f"  {YELLOW}Subsequent runs will load the saved index (~1 second).{RESET}\n")

    # =========================================================================
    # Launch the application
    # =========================================================================
    # main() handles everything: welcome banner → initialization → main loop
    # It catches its own exceptions and exits gracefully.
    # =========================================================================

    main()
