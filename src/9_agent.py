"""
=============================================================================
9. AGENTS — LLM-Powered Decision Makers That Use Tools Autonomously
=============================================================================

PURPOSE:
    This file teaches you how to build a LangChain AGENT — an LLM that can
    DECIDE which tools to use, in what order, and how to combine their results
    to answer complex questions.

WHAT IS AN AGENT? (vs. a Chain)
    A CHAIN is like a conveyor belt:
        Input -> Step 1 -> Step 2 -> Step 3 -> Output
        The path is FIXED. Every question goes through the same steps.

    An AGENT is like a doctor doing differential diagnosis:
        Input -> LLM thinks: "What do I need to find out?"
              -> Picks a tool (e.g., search symptoms database)
              -> Reads the result: "Hmm, I need more info..."
              -> Picks another tool (e.g., look up a medical test)
              -> Reads that result: "Now I can answer!"
              -> Generates final response

    The KEY difference: the LLM DECIDES the path at runtime.
    Different questions take different paths through different tools.

THE AGENT LOOP (simplified):
    ┌─────────────────────────────────────────────────────────┐
    │  1. User asks a question                                │
    │  2. LLM sees the question + available tools             │
    │  3. LLM decides: "I should use tool X with input Y"     │
    │  4. Tool X runs with input Y, returns a result          │
    │  5. LLM sees the result                                 │
    │  6. LLM decides: need more info? → go to step 3         │
    │                   have enough?    → generate final answer│
    │  7. Return final answer to user                         │
    └─────────────────────────────────────────────────────────┘

WHAT THIS FILE BUILDS:
    - 4 tools: search_symptoms, lookup_medical_test, get_diagnosis_info,
               search_medical_knowledge (RAG-based)
    - An agent that can use all 4 tools to answer medical questions
    - Memory so the agent remembers previous conversation turns
    - A get_agent() function for importing into other files

THE RAG PIPELINE SO FAR:
    File 1: Basic chains (LCEL)
    File 2: Document loaders
    File 3: Text splitters
    File 4: Embeddings
    File 5: Vector stores
    File 6: RAG chain (retriever + LLM)
    File 7: Memory (conversation history)
    File 8: Tools (custom tool definitions)
    File 9: Agents (LLM + tools + reasoning) ← YOU ARE HERE

USAGE:
    # Run standalone demo:
    python src/9_agent.py

    # Import in other files:
    from nine_agent import get_agent

=============================================================================
"""

import sys
import json
from pathlib import Path

# =============================================================================
# PATH SETUP — So Python can find our config.py
# =============================================================================
# sys.path.insert(0, ...) adds the src/ directory to Python's module search path.
# This lets us do "from config import ..." even when running from project root.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import llm, embeddings, PATHS


# =============================================================================
# IMPORTS — Agent Components
# =============================================================================
# We need quite a few imports for agents. Here's what each one does:
#
# From langchain_core:
#   - ChatPromptTemplate:         Build the agent's prompt with system/human/placeholders
#   - MessagesPlaceholder:        Dynamic placeholder for chat history & agent scratchpad
#   - StrOutputParser:            Convert LLM output to plain string (for RAG chain)
#
# From langchain.agents:
#   - create_tool_calling_agent:  Create an agent that uses native tool calling
#   - AgentExecutor:              The loop that runs the agent (observe -> think -> act)
#   - tool (decorator):           Turn a Python function into a LangChain tool
#
# From langchain_community:
#   - FAISS:                      Our vector store for RAG retrieval
#
# From langchain.text_splitter:
#   - RecursiveCharacterTextSplitter: Split documents into chunks for embedding
#
# From langchain.schema:
#   - Document:                   LangChain's standard document class
#
# From langchain_core.runnables:
#   - RunnablePassthrough:        Pass input through unchanged (for RAG chain)
#   - RunnableWithMessageHistory: Wrap any runnable to add conversation memory
#
# From langchain_community.chat_message_histories:
#   - ChatMessageHistory:         In-memory storage for conversation messages
# =============================================================================

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory


# =============================================================================
# =============================================================================
#
#    SECTION 1: FOUR APPROACHES TO BUILDING AGENTS — COMPARISON
#
# =============================================================================
# =============================================================================
#
# There are multiple ways to build agents in LangChain. Each has trade-offs.
# We'll explain all 4 approaches so you understand the landscape, then we'll
# implement Approach 1 (create_tool_calling_agent) because it's the best fit
# for our stack (Groq + Llama 3.3 which supports native tool calling).
#
# ┌────────────────────────────┬──────────────┬──────────────────────────────────┐
# │ Approach                   │ Complexity   │ Best For                         │
# ├────────────────────────────┼──────────────┼──────────────────────────────────┤
# │ 1. create_tool_calling_    │ Low          │ Modern LLMs with tool calling    │
# │    agent                   │              │ (GPT-4, Llama 3.3, Claude, etc.) │
# │                            │              │ ← WE USE THIS                    │
# ├────────────────────────────┼──────────────┼──────────────────────────────────┤
# │ 2. create_react_agent      │ Medium       │ Older LLMs without native tool   │
# │    (legacy ReAct)          │              │ calling support                  │
# ├────────────────────────────┼──────────────┼──────────────────────────────────┤
# │ 3. LangGraph               │ High         │ Complex multi-step workflows,    │
# │                            │              │ conditional branching, cycles     │
# ├────────────────────────────┼──────────────┼──────────────────────────────────┤
# │ 4. Custom agent loop       │ Highest      │ Full control, unique behaviors,  │
# │    (manual)                │              │ non-standard tool calling         │
# └────────────────────────────┴──────────────┴──────────────────────────────────┘
#
# -----------------------------------------------------------------------------
# APPROACH 1: create_tool_calling_agent (CHOSEN)
# -----------------------------------------------------------------------------
# HOW IT WORKS:
#   Modern LLMs (GPT-4, Llama 3.3, Claude 3, Gemini, etc.) have been trained
#   to output STRUCTURED tool calls — not just text. When the LLM wants to use
#   a tool, it outputs a special JSON-like structure:
#
#     {"name": "search_symptoms", "arguments": {"query": "chest pain"}}
#
#   The LLM's API handles this natively — no text parsing needed!
#   create_tool_calling_agent leverages this native capability.
#
# WHY WE CHOSE IT:
#   - Llama 3.3 70B (on Groq) supports native tool/function calling
#   - Most reliable: the LLM outputs structured JSON, not free text to parse
#   - Less error-prone: no regex/text parsing that can break on unexpected output
#   - Fastest: single LLM call can produce the tool call, no retries needed
#
# CODE:
#   from langchain.agents import create_tool_calling_agent, AgentExecutor
#
#   agent = create_tool_calling_agent(
#       llm=llm,                  # Must support tool calling
#       tools=tools,              # List of LangChain tools
#       prompt=agent_prompt,      # Must include agent_scratchpad placeholder
#   )
#
#   executor = AgentExecutor(
#       agent=agent,
#       tools=tools,
#       verbose=True,             # Print the agent's reasoning
#   )
#
#   result = executor.invoke({"input": "What are diabetes symptoms?"})
#
# UNDER THE HOOD:
#   1. LLM receives: system prompt + tools schema + user question
#   2. LLM outputs: a tool_call message (structured, not text)
#      e.g., AIMessage(tool_calls=[{"name": "search_symptoms", "args": {...}}])
#   3. AgentExecutor: calls the tool, gets result
#   4. LLM receives: the tool result as a ToolMessage
#   5. LLM decides: call another tool, or generate final answer
#   6. Repeat until done or max_iterations reached
#
# -----------------------------------------------------------------------------
# APPROACH 2: create_react_agent (Legacy ReAct with text parsing)
# -----------------------------------------------------------------------------
# HOW IT WORKS:
#   ReAct (Reasoning + Acting) agents use a TEXT-BASED protocol. The LLM is
#   prompted to follow a strict format:
#
#     Thought: I need to find symptoms related to chest pain
#     Action: search_symptoms
#     Action Input: chest pain
#     Observation: [tool result appears here]
#     Thought: Now I have the symptoms, I can answer
#     Final Answer: Chest pain can be related to...
#
#   The agent PARSES this text output to extract the action and input.
#   This was the standard before LLMs had native tool calling.
#
# WHY NOT CHOSEN:
#   - Relies on text parsing (regex) — breaks if LLM doesn't follow format exactly
#   - Less reliable than native tool calling
#   - Needs more prompt engineering to get consistent formatting
#   - Llama 3.3 supports native tool calling, so ReAct is unnecessary overhead
#
# CODE (for reference — you'd use this with older models):
#   from langchain.agents import create_react_agent, AgentExecutor
#   from langchain import hub
#
#   # Pull the standard ReAct prompt from LangChain Hub
#   # This prompt teaches the LLM the Thought/Action/Observation format
#   react_prompt = hub.pull("hwchase17/react")
#
#   # Or build your own ReAct prompt:
#   # react_prompt = PromptTemplate.from_template("""
#   # Answer the following questions as best you can.
#   # You have access to the following tools:
#   # {tools}
#   #
#   # Use the following format:
#   # Question: the input question
#   # Thought: think about what to do
#   # Action: the action to take, must be one of [{tool_names}]
#   # Action Input: the input to the action
#   # Observation: the result of the action
#   # ... (repeat Thought/Action/Action Input/Observation as needed)
#   # Thought: I now know the final answer
#   # Final Answer: the final answer to the original question
#   #
#   # Begin!
#   # Question: {input}
#   # Thought: {agent_scratchpad}
#   # """)
#
#   react_agent = create_react_agent(
#       llm=llm,
#       tools=tools,
#       prompt=react_prompt,      # Must have {tools}, {tool_names}, {agent_scratchpad}
#   )
#
#   executor = AgentExecutor(agent=react_agent, tools=tools, verbose=True)
#   result = executor.invoke({"input": "What are diabetes symptoms?"})
#
# -----------------------------------------------------------------------------
# APPROACH 3: LangGraph (preview for Phase 2)
# -----------------------------------------------------------------------------
# HOW IT WORKS:
#   LangGraph is LangChain's framework for building STATEFUL, MULTI-STEP
#   agent workflows as GRAPHS. Instead of a simple loop, you define nodes
#   (steps) and edges (transitions) — including conditional edges.
#
# WHEN TO USE:
#   - Complex workflows with branching logic (if symptom is severe -> urgent path)
#   - Multi-agent systems (triage agent -> specialist agent -> review agent)
#   - Workflows that need human-in-the-loop approval steps
#   - Long-running tasks that need persistence and resumability
#   - When you outgrow AgentExecutor's simple loop
#
# WHY NOT CHOSEN (yet):
#   - Overkill for our current use case (simple Q&A with tools)
#   - Higher learning curve — need to understand graph concepts
#   - We'll explore this in Phase 2 of VaidyaBarta when we build
#     multi-step diagnostic workflows
#
# CODE (brief preview — we'll build this properly in Phase 2):
#   from langgraph.prebuilt import create_react_agent as create_langgraph_agent
#   from langgraph.checkpoint.memory import MemorySaver
#
#   # LangGraph's create_react_agent is DIFFERENT from langchain's!
#   # It creates a full graph-based agent with built-in:
#   #   - State management (conversation history, intermediate results)
#   #   - Checkpointing (save/resume long conversations)
#   #   - Human-in-the-loop (pause for approval before dangerous actions)
#
#   memory = MemorySaver()  # Checkpoint-based memory
#
#   # This creates a full graph, not just an agent
#   graph_agent = create_langgraph_agent(
#       model=llm,
#       tools=tools,
#       checkpointer=memory,
#   )
#
#   # Invoke with a thread_id for conversation tracking
#   config = {"configurable": {"thread_id": "patient-123"}}
#   result = graph_agent.invoke(
#       {"messages": [("human", "What are diabetes symptoms?")]},
#       config=config,
#   )
#
#   # The graph approach gives you:
#   #   - Automatic state persistence between calls
#   #   - Ability to add custom nodes (e.g., "check_severity" node)
#   #   - Conditional routing (e.g., urgent symptoms -> different path)
#   #   - Visualization: graph_agent.get_graph().draw_mermaid()
#
#   # EXAMPLE: Custom diagnostic graph (Phase 2 preview)
#   # from langgraph.graph import StateGraph, END
#   #
#   # class DiagnosticState(TypedDict):
#   #     messages: list
#   #     symptoms: list
#   #     severity: str
#   #     recommended_tests: list
#   #
#   # graph = StateGraph(DiagnosticState)
#   # graph.add_node("triage", triage_agent)
#   # graph.add_node("specialist", specialist_agent)
#   # graph.add_node("recommend_tests", test_recommender)
#   # graph.add_edge("triage", "specialist")
#   # graph.add_conditional_edges("specialist", route_by_severity,
#   #     {"high": "recommend_tests", "low": END})
#   # graph.add_edge("recommend_tests", END)
#   # diagnostic_app = graph.compile(checkpointer=memory)
#
# -----------------------------------------------------------------------------
# APPROACH 4: Custom Agent Loop (manual implementation)
# -----------------------------------------------------------------------------
# HOW IT WORKS:
#   You write the entire agent loop yourself in plain Python. No framework
#   magic — you control every step. This gives you maximum flexibility but
#   requires handling all the edge cases yourself.
#
# WHEN TO USE:
#   - When AgentExecutor's behavior doesn't match your needs
#   - When you need custom error handling, retries, or fallback logic
#   - When you want to understand exactly what happens under the hood
#   - For educational purposes (understanding agents deeply)
#
# CODE (full working example):
#   from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
#
#   def custom_agent_loop(question: str, tools: list, max_iterations: int = 5):
#       """A manual agent loop — what AgentExecutor does under the hood."""
#
#       # Build a tools lookup dict: {"tool_name": tool_function}
#       tools_by_name = {t.name: t for t in tools}
#
#       # Start with the user's question
#       messages = [
#           SystemMessage(content="You are a medical assistant with tools."),
#           HumanMessage(content=question),
#       ]
#
#       for iteration in range(max_iterations):
#           # Step 1: Ask the LLM what to do
#           # bind_tools() tells the LLM about available tools
#           response = llm.bind_tools(tools).invoke(messages)
#           messages.append(response)
#
#           # Step 2: Check if the LLM wants to call a tool
#           if not response.tool_calls:
#               # No tool calls — the LLM is done, return its answer
#               return response.content
#
#           # Step 3: Execute each tool call
#           for tool_call in response.tool_calls:
#               tool_name = tool_call["name"]
#               tool_args = tool_call["args"]
#
#               # Find and run the tool
#               if tool_name in tools_by_name:
#                   result = tools_by_name[tool_name].invoke(tool_args)
#               else:
#                   result = f"Error: Unknown tool '{tool_name}'"
#
#               # Step 4: Add the tool result as a ToolMessage
#               messages.append(ToolMessage(
#                   content=str(result),
#                   tool_call_id=tool_call["id"],
#               ))
#
#           # Loop back to Step 1 — LLM sees the tool results and decides next
#
#       return "Max iterations reached. Could not complete the task."
#
#   # Usage:
#   # answer = custom_agent_loop("What tests for diabetes?", tools=my_tools)
#
# WHY NOT CHOSEN:
#   - More code to write and maintain
#   - Need to handle edge cases: tool errors, max iterations, parsing failures
#   - AgentExecutor already handles all of this for us
#   - But great for learning! The code above shows exactly what AgentExecutor does.
#
# =============================================================================


# =============================================================================
# =============================================================================
#
#    SECTION 2: LOADING THE VECTOR STORE (for RAG tool)
#
# =============================================================================
# =============================================================================
# We replicate the vectorstore loading/building pattern from 5_vector_store.py.
# The RAG tool needs a retriever to search the medical knowledge base.
#
# PATTERN: Try to load from disk first (fast, ~1s).
#          If no saved index exists, build it from scratch (slower, ~30s).
#          This way the agent works whether or not you've run 5_vector_store.py.
# =============================================================================

def _load_medical_documents():
    """
    Load medical documents from the JSON knowledge base file.
    Identical pattern to 5_vector_store.py — load JSON, convert to Documents.

    Returns:
        list[Document]: LangChain Document objects ready for splitting.
    """
    knowledge_base_path = PATHS["knowledge_base"]

    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {knowledge_base_path}\n"
            f"Run this first: python scripts/prepare_data.py"
        )

    with open(knowledge_base_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    documents = []
    for item in raw_data:
        doc = Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {}),
        )
        documents.append(doc)

    return documents


def _build_vectorstore():
    """
    Build a FAISS vector store from scratch. Loads docs, splits, embeds.

    Returns:
        FAISS: A ready-to-search vectorstore.
    """
    save_path = PATHS["vectorstore"]
    Path(save_path).mkdir(parents=True, exist_ok=True)

    print("[Agent] Building FAISS vector store from knowledge base...")
    documents = _load_medical_documents()

    # Split into chunks — same settings as 5_vector_store.py
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[Agent] Split {len(documents)} documents into {len(chunks)} chunks")

    # Embed and create FAISS index
    print(f"[Agent] Embedding {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

    # Save so next time we can load instantly
    vectorstore.save_local(str(save_path))
    print(f"[Agent] Saved FAISS index to: {save_path}")

    return vectorstore


def _get_vectorstore():
    """
    Get vectorstore — load from disk if exists, build if not.

    Returns:
        FAISS: Ready-to-use vectorstore.
    """
    index_file = Path(PATHS["vectorstore"]) / "index.faiss"
    if index_file.exists():
        print("[Agent] Loading existing FAISS index...")
        vectorstore = FAISS.load_local(
            folder_path=str(PATHS["vectorstore"]),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        print("[Agent] FAISS index loaded successfully!")
        return vectorstore
    else:
        return _build_vectorstore()


# =============================================================================
# =============================================================================
#
#    SECTION 3: DEFINING TOOLS — The Agent's Capabilities
#
# =============================================================================
# =============================================================================
#
# Tools are Python functions that the agent can call. Each tool has:
#   - A name:        used by the LLM to refer to the tool
#   - A description: the LLM reads this to decide WHEN to use the tool
#   - Input schema:  what arguments the tool accepts (from type hints + docstring)
#   - A function:    the actual Python code that runs
#
# The @tool decorator from LangChain converts a regular Python function into
# a LangChain Tool object. It automatically:
#   1. Uses the function name as the tool name
#   2. Uses the docstring as the tool description
#   3. Uses type hints to define the input schema
#
# CRITICAL: The docstring is what the LLM reads to decide if/when to use the tool.
#   A bad docstring = the agent won't know when to use the tool.
#   Write descriptions from the LLM's perspective: "Use this tool when..."
#
# WHY RECREATE TOOLS INLINE (instead of importing from 8_tools.py)?
#   - Avoids circular import issues between files
#   - Makes this file self-contained and runnable on its own
#   - In production, you'd put tools in a separate module and import them
#   - For learning, having everything in one file makes it easier to follow
#
# =============================================================================


# =============================================================================
# TOOL DATA — Load JSON files for the 3 custom tools
# =============================================================================
# We load the raw JSON data files that our tools will search through.
# These are simple lists of strings (symptoms, tests, diagnoses).
# In a production app, these would be database queries instead of JSON files.
# =============================================================================

def _load_json_data(filename):
    """
    Load a JSON file from the raw data directory.

    Args:
        filename (str): Name of the JSON file (e.g., "chief_complaints.json").

    Returns:
        list: Parsed JSON data (list of strings for our data files).
    """
    filepath = PATHS["raw_data"] / filename
    if not filepath.exists():
        print(f"[Warning] Data file not found: {filepath}")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# Load all three data files at module level so tools have instant access.
# This runs once when the file is imported or executed — not on every tool call.
_symptoms_data = _load_json_data("chief_complaints.json")
_tests_data = _load_json_data("medical_tests_list.json")
_diagnosis_data = _load_json_data("diagnosis.json")


# =============================================================================
# TOOL 1: search_symptoms — Search the chief complaints / symptoms database
# =============================================================================
# The @tool decorator transforms this function into a LangChain Tool.
#
# How the LLM decides to use this tool:
#   1. LLM sees the tool name: "search_symptoms"
#   2. LLM reads the docstring: "Search the medical symptoms database..."
#   3. If the user's question is about symptoms, the LLM calls this tool
#   4. The LLM provides the 'query' argument extracted from the user's question
#
# How the search works:
#   Simple case-insensitive substring matching. Not sophisticated, but works
#   well for exact or partial matches in our structured data.
#   In production, you'd use fuzzy matching (fuzzywuzzy) or vector search.
# =============================================================================

@tool
def search_symptoms(query: str) -> str:
    """Search the medical symptoms and chief complaints database.
    Use this tool when the user asks about symptoms, chief complaints,
    or what symptoms are associated with a condition.
    Input should be a symptom name or keyword like 'chest pain' or 'headache'.
    Returns matching symptoms/complaints from the database."""

    # Case-insensitive search: convert query to lowercase, check if it appears
    # as a substring in each symptom entry (also lowercased)
    query_lower = query.lower()
    matches = [
        symptom for symptom in _symptoms_data
        if query_lower in symptom.lower()
    ]

    if matches:
        # Limit to 15 results to keep the response manageable for the LLM.
        # Too many results = LLM might get confused or hit token limits.
        limited = matches[:15]
        result = f"Found {len(matches)} matching symptoms/complaints:\n"
        result += "\n".join(f"  - {s}" for s in limited)
        if len(matches) > 15:
            result += f"\n  ... and {len(matches) - 15} more matches"
        return result
    else:
        return f"No symptoms found matching '{query}'. Try broader terms like 'pain', 'fever', or 'breathing'."


# =============================================================================
# TOOL 2: lookup_medical_test — Search the medical tests database
# =============================================================================
# Same pattern as search_symptoms, but searches the medical tests list.
# This tool helps when the user asks about diagnostic tests, lab work,
# imaging studies, or what tests to order for a condition.
# =============================================================================

@tool
def lookup_medical_test(query: str) -> str:
    """Search the medical tests and diagnostic procedures database.
    Use this tool when the user asks about medical tests, lab work,
    imaging studies, diagnostic procedures, or what tests to order.
    Input should be a test name or keyword like 'blood sugar' or 'CT scan'.
    Returns matching tests from the database."""

    query_lower = query.lower()
    matches = [
        test for test in _tests_data
        if query_lower in test.lower()
    ]

    if matches:
        limited = matches[:15]
        result = f"Found {len(matches)} matching medical tests:\n"
        result += "\n".join(f"  - {t}" for t in limited)
        if len(matches) > 15:
            result += f"\n  ... and {len(matches) - 15} more matches"
        return result
    else:
        return f"No tests found matching '{query}'. Try broader terms like 'blood', 'scan', or 'urine'."


# =============================================================================
# TOOL 3: get_diagnosis_info — Search the diagnoses database
# =============================================================================
# Searches the diagnosis list. Useful when the user asks about specific
# diseases, conditions, or diagnosis-related information.
# =============================================================================

@tool
def get_diagnosis_info(query: str) -> str:
    """Search the medical diagnoses and conditions database.
    Use this tool when the user asks about a specific disease, medical
    condition, or diagnosis. Input should be a condition name or keyword
    like 'diabetes' or 'hypertension'.
    Returns matching diagnoses from the database."""

    query_lower = query.lower()
    matches = [
        diagnosis for diagnosis in _diagnosis_data
        if query_lower in diagnosis.lower()
    ]

    if matches:
        limited = matches[:15]
        result = f"Found {len(matches)} matching diagnoses/conditions:\n"
        result += "\n".join(f"  - {d}" for d in limited)
        if len(matches) > 15:
            result += f"\n  ... and {len(matches) - 15} more matches"
        return result
    else:
        return f"No diagnoses found matching '{query}'. Try broader terms like 'heart', 'lung', or 'skin'."


# =============================================================================
# TOOL 4: search_medical_knowledge — RAG-based search over the knowledge base
# =============================================================================
# This is the most powerful tool. Instead of simple substring matching on lists,
# it uses the FAISS vector store to do SEMANTIC search over the full medical
# knowledge base (enriched documents with detailed medical information).
#
# HOW IT DIFFERS FROM TOOLS 1-3:
#   Tools 1-3: Search simple LISTS of names (symptoms, tests, diagnoses)
#              Good for: "Is X in our database?" or "What matches keyword Y?"
#              Returns: just the names/labels
#
#   Tool 4:    Searches DOCUMENTS with detailed content (descriptions, causes,
#              treatments, risk factors, etc.)
#              Good for: "Explain X", "What causes Y?", "How is Z treated?"
#              Returns: relevant paragraphs of medical information
#
# IMPLEMENTATION:
#   We build a mini RAG chain (retriever + prompt + LLM) and wrap it as a tool.
#   When the agent calls this tool, the RAG chain:
#     1. Embeds the query
#     2. Searches FAISS for relevant document chunks
#     3. Passes those chunks + the query to the LLM
#     4. Returns a synthesized answer based on the retrieved context
# =============================================================================

# Build the RAG chain components
# We initialize these at module level so they're ready when the tool is called.
# The vectorstore loading happens lazily — only when first needed.

_vectorstore = None  # Lazy initialization — loaded on first tool call
_rag_chain = None    # Built after vectorstore is loaded


def _get_rag_chain():
    """
    Build (or return cached) RAG chain for the search_medical_knowledge tool.

    Uses lazy initialization: the vectorstore and chain are only built/loaded
    the first time this function is called. After that, the cached versions
    are returned instantly.

    Returns:
        A LangChain LCEL chain: retriever + prompt + LLM + parser
    """
    global _vectorstore, _rag_chain

    # If already built, return the cached chain
    if _rag_chain is not None:
        return _rag_chain

    # Load or build the vectorstore
    _vectorstore = _get_vectorstore()

    # Create a retriever from the vectorstore
    # Using MMR (Maximal Marginal Relevance) for diverse results
    # k=4: return 4 document chunks
    # fetch_k=10: consider top 10 candidates, then pick 4 diverse ones
    retriever = _vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10},
    )

    # RAG prompt — tells the LLM to answer based on the retrieved context
    rag_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a medical knowledge assistant. Answer the question based "
            "ONLY on the provided context. If the context doesn't contain "
            "enough information, say so honestly. Be concise but thorough."
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion: {question}"
        ),
    ])

    # Helper function to format retrieved documents into a single string
    def format_docs(docs):
        """Join document contents with double newlines for readability."""
        return "\n\n".join(doc.page_content for doc in docs)

    # Build the RAG chain using LCEL
    # This is the same pattern from 6_rag_chain.py:
    #   1. {"context": retriever | format_docs, "question": passthrough}
    #      → retrieves docs and formats them, while passing the question through
    #   2. | rag_prompt
    #      → fills in {context} and {question} in the prompt template
    #   3. | llm
    #      → sends the formatted prompt to the LLM
    #   4. | StrOutputParser()
    #      → extracts the response string from the AIMessage
    _rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return _rag_chain


@tool
def search_medical_knowledge(query: str) -> str:
    """Search the comprehensive medical knowledge base using semantic search.
    Use this tool when the user asks detailed questions about medical topics,
    needs explanations about diseases, treatments, causes, risk factors,
    or any in-depth medical information. This tool searches through detailed
    medical documents and provides synthesized answers.
    Input should be a medical question or topic like 'hypertension treatment'
    or 'diabetes risk factors'.
    Returns a detailed answer based on the medical knowledge base."""

    try:
        # Get (or build) the RAG chain and invoke it with the query
        rag_chain = _get_rag_chain()
        result = rag_chain.invoke(query)
        return result
    except FileNotFoundError as e:
        # This happens if the knowledge base hasn't been created yet
        return (
            f"Medical knowledge base not available: {e}\n"
            f"Please run 'python scripts/prepare_data.py' first to create the knowledge base."
        )
    except Exception as e:
        # Catch-all for any other errors (network issues, embedding failures, etc.)
        return f"Error searching medical knowledge base: {e}"


# =============================================================================
# =============================================================================
#
#    SECTION 4: CREATING THE AGENT
#
# =============================================================================
# =============================================================================
#
# Now we combine everything:
#   1. All 4 tools
#   2. A prompt that tells the LLM it's a medical assistant with tools
#   3. create_tool_calling_agent to build the agent
#   4. AgentExecutor to run the agent loop
#   5. Memory to remember previous conversation turns
#
# THE AGENT PROMPT:
#   The prompt is critical — it defines the agent's personality, capabilities,
#   and constraints. For a medical agent, we include:
#     - System message: medical context, safety disclaimers, behavior rules
#     - MessagesPlaceholder("chat_history"): where previous conversation goes
#     - Human message: the current user question
#     - MessagesPlaceholder("agent_scratchpad"): where tool calls/results go
#
#   ABOUT agent_scratchpad:
#     This is a SPECIAL placeholder that AgentExecutor uses internally.
#     It's where the agent's "working memory" goes — the sequence of:
#       AIMessage(tool_calls=[...])  →  ToolMessage(content="...")  →  ...
#     You MUST include this in your prompt, or the agent won't work.
#     You never fill it in yourself — AgentExecutor manages it automatically.
#
# =============================================================================


# =============================================================================
# THE 4 TOOLS — Combined into a single list for the agent
# =============================================================================
# The order doesn't matter — the LLM reads all tool descriptions and picks
# the most appropriate one for each question.
# =============================================================================

all_tools = [
    search_symptoms,
    lookup_medical_test,
    get_diagnosis_info,
    search_medical_knowledge,
]


# =============================================================================
# THE AGENT PROMPT — Medical assistant with safety disclaimers
# =============================================================================
# This prompt shapes the agent's entire behavior. Key elements:
#
# 1. System message:
#    - Defines the role: medical assistant for VaidyaBarta
#    - Lists capabilities (the tools it can use)
#    - Includes medical disclaimer (CRITICAL for any health-related AI)
#    - Provides behavioral guidelines (be accurate, cite sources, etc.)
#
# 2. chat_history placeholder:
#    - Filled by RunnableWithMessageHistory with previous conversation turns
#    - Allows the agent to reference earlier questions/answers
#    - Empty list on first message
#
# 3. Human message:
#    - The current user question — {input} is the standard key for agents
#
# 4. agent_scratchpad placeholder:
#    - Managed by AgentExecutor internally
#    - Contains the sequence of tool calls and their results
#    - The agent uses this to track what it has already done
# =============================================================================

agent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a knowledgeable medical assistant for VaidyaBarta, a medical information system.

YOUR CAPABILITIES:
You have access to the following tools:
1. search_symptoms — Search symptoms and chief complaints database
2. lookup_medical_test — Search medical tests and diagnostic procedures
3. get_diagnosis_info — Search diagnoses and medical conditions
4. search_medical_knowledge — Semantic search over detailed medical documents (RAG)

GUIDELINES:
- Use the most appropriate tool(s) for each question
- You can use MULTIPLE tools for complex questions
- For symptom-related questions, prefer search_symptoms
- For test/procedure questions, prefer lookup_medical_test
- For diagnosis/condition lookups, prefer get_diagnosis_info
- For detailed explanations, causes, treatments, prefer search_medical_knowledge
- Combine tool results to give comprehensive answers
- If a tool returns no results, try a different tool or broader search terms
- Always be accurate — do not make up medical information
- Cite which tools/sources informed your answer when relevant

MEDICAL DISCLAIMER:
The information provided is for educational and informational purposes ONLY.
It is NOT a substitute for professional medical advice, diagnosis, or treatment.
Always seek the advice of a qualified healthcare provider with any questions
regarding a medical condition. Never disregard professional medical advice or
delay seeking it because of information provided by this assistant.
If you think you may have a medical emergency, call your doctor or emergency
services immediately."""
    ),
    # =========================================================================
    # MessagesPlaceholder("chat_history"):
    #   This is where previous conversation turns are injected.
    #   When using RunnableWithMessageHistory, the memory system automatically
    #   fills this with a list of HumanMessage/AIMessage from past turns.
    #   On the first message, this is an empty list (no history yet).
    #
    #   optional=True means: don't error if chat_history is not provided.
    #   This lets us test the agent without memory too.
    # =========================================================================
    MessagesPlaceholder("chat_history", optional=True),
    (
        "human",
        "{input}"
    ),
    # =========================================================================
    # MessagesPlaceholder("agent_scratchpad"):
    #   This is REQUIRED for agents. AgentExecutor fills this with:
    #     - AIMessage with tool_calls (what the agent decided to do)
    #     - ToolMessage with results (what the tool returned)
    #     - ... repeat for each tool call iteration
    #
    #   The LLM reads the scratchpad to:
    #     1. See what tools it already called
    #     2. Read the tool results
    #     3. Decide if it needs more tools or can give a final answer
    # =========================================================================
    MessagesPlaceholder("agent_scratchpad"),
])


# =============================================================================
# AGENTEXECUTOR PARAMETERS — Understanding the config options
# =============================================================================
#
# AgentExecutor wraps the agent in a loop and provides several important
# configuration parameters:
#
# ┌──────────────────────────────┬──────────────────────────────────────────────┐
# │ Parameter                    │ What It Does                                 │
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ verbose (bool)               │ If True, prints the agent's reasoning to     │
# │ Default: False               │ the console. Shows tool calls, results, and  │
# │                              │ the agent's "thinking" process. ESSENTIAL    │
# │                              │ for debugging. Set True in dev, False in prod│
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ max_iterations (int)         │ Maximum number of tool-calling rounds before │
# │ Default: 15                  │ the agent is forced to stop. Prevents        │
# │                              │ infinite loops where the agent keeps calling  │
# │                              │ tools without converging on an answer.        │
# │                              │ For medical Q&A, 5 is usually plenty.        │
# │                              │ Higher values (10-15) for complex research.  │
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ handle_parsing_errors (bool  │ What to do when the agent's output can't be  │
# │ or str or callable)          │ parsed as a valid tool call or final answer.  │
# │ Default: False               │                                              │
# │                              │ True: sends a generic error message back to   │
# │                              │   the LLM so it can try again                │
# │                              │ str: sends that string as the error message  │
# │                              │ callable: custom error handling function      │
# │                              │                                              │
# │                              │ ALWAYS set this to True in production!       │
# │                              │ Without it, a parsing error crashes the app. │
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ return_intermediate_steps    │ If True, the output includes the full list   │
# │ (bool)                       │ of (AgentAction, tool_result) tuples showing │
# │ Default: False               │ every tool call the agent made. Useful for:  │
# │                              │ - Debugging: see exactly what the agent did  │
# │                              │ - Logging: record agent behavior             │
# │                              │ - UI: show the agent's reasoning to users    │
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ early_stopping_method (str)  │ What to do when max_iterations is reached:   │
# │ Default: "force"             │                                              │
# │                              │ "force": return a default message like       │
# │                              │   "Agent stopped due to iteration limit"     │
# │                              │ "generate": make one final LLM call WITHOUT  │
# │                              │   tools to generate the best possible answer │
# │                              │   from the information gathered so far.      │
# │                              │                                              │
# │                              │ "generate" is usually better — it gives a    │
# │                              │ partial answer instead of a dead-end message.│
# ├──────────────────────────────┼──────────────────────────────────────────────┤
# │ max_execution_time (float)   │ Maximum total time in seconds. If exceeded,  │
# │ Default: None (no limit)     │ agent stops even if max_iterations not hit.  │
# │                              │ Useful for APIs with timeout requirements.   │
# │                              │ e.g., max_execution_time=30.0 (30 seconds)  │
# └──────────────────────────────┴──────────────────────────────────────────────┘
#
# =============================================================================


# =============================================================================
# MEMORY — Remembering conversation history across turns
# =============================================================================
#
# Agents are STATELESS by default — each .invoke() call starts fresh.
# To make the agent remember previous questions and answers, we use:
#
# 1. ChatMessageHistory:
#    - Simple in-memory store for messages (HumanMessage, AIMessage)
#    - Each "session" gets its own history (identified by session_id)
#    - NOTE: In-memory = lost when the process exits. For production,
#      use RedisChatMessageHistory, SQLChatMessageHistory, etc.
#
# 2. RunnableWithMessageHistory:
#    - Wraps any Runnable (including AgentExecutor) to automatically:
#      a. Load previous messages from history before the LLM call
#      b. Save the new human message and AI response after the call
#    - Uses a factory function to get/create history for a session_id
#
# HOW MEMORY FLOWS THROUGH THE AGENT:
#   Turn 1: User asks "What are diabetes symptoms?"
#           chat_history = []  (empty, first message)
#           Agent answers about diabetes symptoms
#           History saved: [HumanMessage("What are diabetes symptoms?"),
#                          AIMessage("Diabetes symptoms include...")]
#
#   Turn 2: User asks "What tests should I get for that?"
#           chat_history = [HumanMessage("...diabetes..."), AIMessage("...")]
#           Agent sees "that" and knows from history it means diabetes!
#           Agent calls lookup_medical_test("diabetes")
#           History saved: [turn1_human, turn1_ai, turn2_human, turn2_ai]
#
#   Without memory, "that" in Turn 2 would be meaningless — the agent
#   wouldn't know what condition the user is referring to.
#
# =============================================================================

# Store for chat histories — one per session
# dict: session_id -> ChatMessageHistory
_message_stores = {}


def _get_session_history(session_id: str) -> ChatMessageHistory:
    """
    Get or create a ChatMessageHistory for a given session.

    This function is called by RunnableWithMessageHistory to load/create
    the history store for each conversation session.

    Args:
        session_id (str): Unique identifier for this conversation.
            Could be a user ID, patient ID, or random UUID.

    Returns:
        ChatMessageHistory: The message store for this session.
    """
    if session_id not in _message_stores:
        _message_stores[session_id] = ChatMessageHistory()
    return _message_stores[session_id]


# =============================================================================
# get_agent() — Factory function that builds and returns the full agent
# =============================================================================
# This is the main function other files import:
#   from nine_agent import get_agent
#   agent = get_agent()
#   result = agent.invoke(
#       {"input": "What are diabetes symptoms?"},
#       config={"configurable": {"session_id": "patient-123"}},
#   )
#
# WHY a factory function instead of a module-level agent?
#   1. Lazy initialization: vectorstore loading/building only happens when needed
#   2. Testability: can create multiple agents with different configs in tests
#   3. Clean imports: importing this file doesn't trigger heavy initialization
#   4. Flexibility: could accept parameters to customize agent behavior
# =============================================================================

def get_agent():
    """
    Build and return the complete medical agent with memory.

    Creates:
        1. A tool-calling agent (create_tool_calling_agent)
        2. An AgentExecutor to run the agent loop
        3. A RunnableWithMessageHistory wrapper for conversation memory

    Returns:
        RunnableWithMessageHistory: The memory-wrapped agent.
        Call with:
            agent.invoke(
                {"input": "your question"},
                config={"configurable": {"session_id": "any-unique-id"}},
            )

    The returned agent:
        - Has access to 4 tools (symptoms, tests, diagnosis, RAG knowledge)
        - Remembers conversation history per session_id
        - Limits to 5 iterations per question (prevents infinite loops)
        - Handles parsing errors gracefully (no crashes on malformed LLM output)
        - Prints reasoning steps to console (verbose=True)
    """

    # =========================================================================
    # Step 1: Create the tool-calling agent
    # =========================================================================
    # create_tool_calling_agent combines:
    #   - The LLM (with tool-calling capability)
    #   - The tools (what the LLM can call)
    #   - The prompt (how the LLM is instructed)
    #
    # It returns an agent "Runnable" — but this Runnable alone doesn't run
    # the agent loop. It just does ONE step: decide what tool to call next
    # (or generate a final answer). AgentExecutor handles the loop.
    # =========================================================================

    agent = create_tool_calling_agent(
        llm=llm,
        tools=all_tools,
        prompt=agent_prompt,
    )

    # =========================================================================
    # Step 2: Wrap in AgentExecutor (the agent loop)
    # =========================================================================
    # AgentExecutor runs the observe -> think -> act loop:
    #   1. Agent decides: call a tool or return final answer
    #   2. If tool call: execute the tool, add result to scratchpad
    #   3. Go back to step 1 (with updated scratchpad)
    #   4. If final answer: return it
    #   5. If max_iterations reached: stop with early_stopping_method
    # =========================================================================

    agent_executor = AgentExecutor(
        agent=agent,
        tools=all_tools,

        # --- Core parameters ---
        verbose=True,                    # Print reasoning to console (great for learning!)
        max_iterations=5,               # Max tool-calling rounds before stopping
        handle_parsing_errors=True,     # Gracefully handle malformed LLM output

        # --- Optional parameters (uncomment to customize) ---
        # return_intermediate_steps=True,  # Include tool call details in output
        # early_stopping_method="generate",  # Generate best answer if max_iterations hit
        # max_execution_time=60.0,        # Timeout after 60 seconds
    )

    # =========================================================================
    # Step 3: Wrap with conversation memory
    # =========================================================================
    # RunnableWithMessageHistory automatically:
    #   - Loads chat_history from the session store BEFORE each invoke
    #   - Saves the new messages AFTER each invoke
    #
    # Parameters:
    #   - agent_executor: the Runnable to wrap (our agent loop)
    #   - _get_session_history: factory function to get/create history stores
    #   - input_messages_key: which key in the input dict contains the user message
    #   - history_messages_key: which key in the prompt has the MessagesPlaceholder
    # =========================================================================

    agent_with_memory = RunnableWithMessageHistory(
        agent_executor,
        _get_session_history,
        input_messages_key="input",           # Key in input dict: {"input": "user's question"}
        history_messages_key="chat_history",  # Must match MessagesPlaceholder name in prompt
    )

    return agent_with_memory


# =============================================================================
# =============================================================================
#
#    SECTION 5: DEMO — Running the Agent with Different Questions
#
# =============================================================================
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  9. Agents — Medical Assistant with Tool Calling")
    print("=" * 70)

    # =========================================================================
    # Create the agent
    # =========================================================================
    print("\n[Setup] Creating the medical agent...")
    print("[Setup] This will load the vectorstore (may take a moment on first run)...")
    medical_agent = get_agent()
    print("[Setup] Agent created successfully!\n")

    # =========================================================================
    # Configuration for memory
    # =========================================================================
    # session_id groups messages into a single conversation.
    # All questions below use the same session_id, so the agent remembers
    # earlier answers when answering later questions.
    # =========================================================================

    config = {"configurable": {"session_id": "demo-session-001"}}

    # =========================================================================
    # QUESTION 1: Symptom-related question
    # =========================================================================
    # Expected behavior: Agent should use search_symptoms tool because the
    # question is about symptoms/complaints related to "chest pain".
    #
    # Watch the verbose output — you'll see:
    #   > Entering new AgentExecutor chain...
    #   Invoking: `search_symptoms` with `{'query': 'chest pain'}`
    #   [tool result]
    #   > Finished chain.
    # =========================================================================

    print("=" * 70)
    print("  QUESTION 1: Symptom-related (expects search_symptoms tool)")
    print("=" * 70)

    q1 = "What symptoms are related to chest pain?"
    print(f"\n  User: {q1}\n")

    result1 = medical_agent.invoke({"input": q1}, config=config)

    print(f"\n  Agent: {result1['output']}")

    # =========================================================================
    # QUESTION 2: Test + RAG question
    # =========================================================================
    # Expected behavior: Agent may use lookup_medical_test and/or
    # search_medical_knowledge because the question involves both test
    # recommendations and a medical condition (diabetes).
    #
    # This is where agents shine — they can use MULTIPLE tools for one question.
    # A chain would need you to hardcode which tools to use, but the agent
    # decides on its own.
    # =========================================================================

    print("\n" + "=" * 70)
    print("  QUESTION 2: Test-related (expects lookup_medical_test + maybe RAG)")
    print("=" * 70)

    q2 = "What tests should I order for a patient with diabetes?"
    print(f"\n  User: {q2}\n")

    result2 = medical_agent.invoke({"input": q2}, config=config)

    print(f"\n  Agent: {result2['output']}")

    # =========================================================================
    # QUESTION 3: Knowledge-base question
    # =========================================================================
    # Expected behavior: Agent should use search_medical_knowledge (RAG tool)
    # because the question asks for detailed information about a diagnosis.
    # It might also use get_diagnosis_info for a quick lookup.
    # =========================================================================

    print("\n" + "=" * 70)
    print("  QUESTION 3: Knowledge-base (expects search_medical_knowledge RAG)")
    print("=" * 70)

    q3 = "Tell me about hypertension diagnosis"
    print(f"\n  User: {q3}\n")

    result3 = medical_agent.invoke({"input": q3}, config=config)

    print(f"\n  Agent: {result3['output']}")

    # =========================================================================
    # QUESTION 4: Follow-up question — TESTING MEMORY
    # =========================================================================
    # Expected behavior: The agent should understand "it" or "that" refers to
    # hypertension from Question 3. Without memory, the agent would have no
    # idea what "it" means and would either ask for clarification or guess.
    #
    # With memory, the chat_history contains:
    #   [Q1 about chest pain, A1, Q2 about diabetes tests, A2,
    #    Q3 about hypertension, A3]
    # So the agent can resolve "it" to "hypertension" from context.
    #
    # This demonstrates why memory is critical for natural conversation:
    # humans constantly use pronouns and references to earlier topics.
    # =========================================================================

    print("\n" + "=" * 70)
    print("  QUESTION 4: Follow-up (TESTING MEMORY)")
    print("=" * 70)
    print("  This question references Q3 — the agent should remember hypertension.")

    q4 = "What are the risk factors for it and what lifestyle changes help?"
    print(f"\n  User: {q4}\n")

    result4 = medical_agent.invoke({"input": q4}, config=config)

    print(f"\n  Agent: {result4['output']}")

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print("""
  What we built:
    - 4 tools: search_symptoms, lookup_medical_test, get_diagnosis_info,
               search_medical_knowledge (RAG)
    - An agent using create_tool_calling_agent (native Llama 3.3 tool calling)
    - AgentExecutor with verbose=True, max_iterations=5, error handling
    - Conversation memory with RunnableWithMessageHistory

  Key concepts:
    - Agents DECIDE which tools to use (unlike chains with fixed paths)
    - The agent_scratchpad tracks tool calls and results within a single turn
    - chat_history tracks messages across multiple turns (memory)
    - Tool descriptions are critical — the LLM reads them to decide what to use

  4 approaches to building agents:
    1. create_tool_calling_agent — native tool calling (what we used)
    2. create_react_agent — legacy ReAct with text parsing
    3. LangGraph — graph-based workflows (Phase 2)
    4. Custom agent loop — manual implementation (max control)

  Next steps:
    - Try asking different questions and watch which tools the agent picks
    - Modify tool descriptions and see how it changes agent behavior
    - Add new tools (e.g., drug interaction checker, appointment scheduler)
    - Move to LangGraph for complex multi-step diagnostic workflows (Phase 2)
""")
