"""
=============================================================================
8. CUSTOM TOOLS — Teaching LLMs to Use Functions (Tool Calling)
=============================================================================

PURPOSE:
    Learn how to create custom tools that an LLM can call. Tools are the
    bridge between "an LLM that can only generate text" and "an AI agent
    that can actually DO things" — search databases, call APIs, run code, etc.

    In this file we build 3 medical tools:
      1. search_symptoms      — fuzzy-match symptoms against our complaints DB
      2. lookup_medical_test   — keyword search our medical tests catalog
      3. get_diagnosis_info    — structured lookup with Pydantic input schema

WHAT YOU WILL LEARN:
    1. Four ways to create tools in LangChain
    2. How tools get their JSON schema (what the LLM actually sees)
    3. How to bind tools to an LLM with llm.bind_tools()
    4. How tool calls appear in the LLM response
    5. Fuzzy string matching with rapidfuzz

THE BIG PICTURE — How Tool Calling Works:

    User: "What tests check blood sugar?"
         |
         v
    ┌──────────────────────────┐
    │  LLM (with bound tools)  │  The LLM doesn't RUN the tool.
    │                          │  It returns a structured request:
    │  "I want to call         │  {
    │   lookup_medical_test    │    "name": "lookup_medical_test",
    │   with query='blood      │    "args": {"query": "blood sugar"}
    │   sugar'"                │  }
    └────────┬─────────────────┘
             |
             v  (Your code extracts the tool call and runs it)
    ┌──────────────────────────┐
    │  lookup_medical_test()   │  Actual Python function executes
    │  → searches JSON data    │  Returns: ["Blood Sugar Fasting", ...]
    └────────┬─────────────────┘
             |
             v  (Results fed back to LLM for final answer)
    ┌──────────────────────────┐
    │  LLM generates response  │  "Based on the search results, the
    │  using tool results      │   following tests check blood sugar: ..."
    └──────────────────────────┘

    KEY INSIGHT: The LLM NEVER executes code. It only REQUESTS tool calls.
    Your application code is the one that actually runs the function.

FOUR WAYS TO CREATE TOOLS IN LANGCHAIN:

    ┌─────────────────────────────┬────────────┬──────────────────────────────┐
    │ Method                      │ Complexity │ When to Use                  │
    ├─────────────────────────────┼────────────┼──────────────────────────────┤
    │ 1. @tool decorator          │ Simplest   │ Quick functions, most cases  │
    │ 2. StructuredTool.from_fn   │ Medium     │ Need Pydantic input schema   │
    │ 3. BaseTool subclass        │ Advanced   │ Complex state, async, caching│
    │ 4. API wrapper pattern      │ Varies     │ Wrapping external REST APIs  │
    └─────────────────────────────┴────────────┴──────────────────────────────┘

RUN:
    python src/8_tools.py

=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
# sys.path trick: Add the src/ directory to Python's module search path so
# that `from config import llm, PATHS` works regardless of where you run
# the script from.
# =============================================================================

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import llm, PATHS

import json
from typing import Optional

# ---------------------------------------------------------------------------
# LangChain tool imports
# ---------------------------------------------------------------------------
# @tool — Decorator that turns any function into a LangChain Tool.
#          The function name becomes the tool name, the docstring becomes the
#          tool description (what the LLM reads to decide when to use it).
#
# StructuredTool — A class for creating tools with explicit Pydantic input
#                  schemas. Gives you more control than @tool decorator.
#                  Use when you need typed, validated, multi-field inputs.
#
# BaseTool — The base class for ALL tools. Subclass it when you need maximum
#            flexibility: custom validation, async support, error handling,
#            caching, or internal state.
# ---------------------------------------------------------------------------
from langchain_core.tools import tool, StructuredTool, BaseTool

# ---------------------------------------------------------------------------
# Pydantic — Used to define the input schema for StructuredTool (tool #3).
# BaseModel: The base class for data models with automatic validation.
# Field: Adds metadata (description, default, constraints) to model fields.
#        The description is what the LLM sees when deciding what args to pass.
# ---------------------------------------------------------------------------
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# rapidfuzz — Fast fuzzy string matching library.
# Why rapidfuzz instead of fuzzywuzzy?
#   - 10-100x faster (written in C++)
#   - No python-Levenshtein dependency headaches
#   - Drop-in replacement API
#
# How fuzzy matching works:
#   "chest pain" vs "Chest pain (cardiac)" → 78% similar
#   It calculates edit distance (how many character changes to transform
#   one string into another), normalized to a 0-100 score.
#
# process.extract() — Finds the top N best matches from a list of choices.
# fuzz.WRatio — "Weighted Ratio" — tries multiple strategies (partial match,
#               token sort, token set) and returns the best score. Most robust.
# ---------------------------------------------------------------------------
from rapidfuzz import process, fuzz


# =============================================================================
# LOAD RAW DATA — Our Medical Knowledge Databases
# =============================================================================
# We load 3 JSON files from data/raw/ that our tools will search against.
# These are simple JSON arrays (lists of strings or objects).
#
# In a production system, these would be databases (PostgreSQL, MongoDB),
# APIs (FHIR server, drug database), or vector stores. For learning,
# JSON files keep things simple and inspectable.
#
# PATHS["raw_data"] is defined in config.py as: PROJECT_ROOT / "data" / "raw"
# =============================================================================

def _load_json(filename: str) -> list:
    """
    Helper to load a JSON file from the raw data directory.

    Why a helper function?
      - DRY (Don't Repeat Yourself) — we load 3 files the same way
      - Consistent error handling in one place
      - Easy to swap to a database later (change one function, not three)
    """
    filepath = PATHS["raw_data"] / filename
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# Load all three datasets at module level (loaded once when file is imported).
# Module-level loading is fine here because:
#   1. JSON files are small (KB, not GB)
#   2. They don't change at runtime
#   3. Loading once avoids repeated file I/O on every tool call
SYMPTOMS_DATA = _load_json("chief_complaints.json")      # List of symptom strings
TESTS_DATA = _load_json("medical_tests_list.json")        # List of test name strings
DIAGNOSIS_DATA = _load_json("diagnosis.json")             # List of diagnosis strings


# =============================================================================
# METHOD 1: THE @tool DECORATOR (Simplest Way to Create Tools)
# =============================================================================
#
# The @tool decorator is the EASIEST way to turn a Python function into a
# LangChain tool. Here's everything it does automatically:
#
#   1. TOOL NAME ← taken from the function name
#      def search_symptoms(...)  →  tool.name = "search_symptoms"
#
#   2. TOOL DESCRIPTION ← taken from the function's docstring
#      """Search for symptoms..."""  →  tool.description = "Search for symptoms..."
#      This is CRITICAL because the LLM reads this description to decide
#      WHEN to call the tool. A bad description = LLM won't use it correctly.
#
#   3. INPUT SCHEMA ← auto-generated from function's type hints
#      def search_symptoms(query: str)  →  {"query": {"type": "string"}}
#      Type hints aren't just for your IDE — LangChain uses them to build
#      the JSON schema that the LLM sees.
#
#   4. The function MUST return a string (the tool's output).
#      The LLM will receive this string as the tool's result.
#
# WHAT THE LLM ACTUALLY SEES (JSON Schema):
#   {
#     "name": "search_symptoms",
#     "description": "Search for matching symptoms...",
#     "parameters": {
#       "type": "object",
#       "properties": {
#         "query": {
#           "type": "string",
#           "description": "The symptom to search for"
#         }
#       },
#       "required": ["query"]
#     }
#   }
#
# The LLM uses this JSON schema to understand:
#   - What the tool does (description)
#   - What inputs it needs (parameters)
#   - What types those inputs should be (string, int, etc.)
#
# DECORATOR OPTIONS:
#   @tool                          — basic, name from function, desc from docstring
#   @tool("custom_name")           — override the tool name
#   @tool(return_direct=True)      — return tool output directly to user (skip LLM)
#   @tool(args_schema=MyModel)     — override auto-generated schema with Pydantic
#
# EXAMPLE — Minimal tool:
#   @tool
#   def add(a: int, b: int) -> str:
#       """Add two numbers together."""
#       return str(a + b)
#
# =============================================================================


@tool
def search_symptoms(query: str) -> str:
    """Search for matching symptoms in the chief complaints database using fuzzy matching.
    Use this tool when a user describes symptoms and you need to find the closest
    matching medical terms. Input should be a symptom description like 'chest pain'
    or 'headache'. Returns top 5 matching symptoms with similarity scores."""

    # -------------------------------------------------------------------------
    # rapidfuzz.process.extract() — The heart of fuzzy matching
    #
    # Parameters:
    #   query        — The string to search for ("chest pain")
    #   SYMPTOMS_DATA — The list of strings to search against
    #   scorer       — The scoring algorithm to use
    #   limit        — Maximum number of results to return
    #
    # scorer=fuzz.WRatio (Weighted Ratio):
    #   Tries multiple matching strategies and picks the best score:
    #     - Simple ratio: direct character comparison
    #     - Partial ratio: finds best substring match (good when query is shorter)
    #     - Token sort ratio: sorts words alphabetically then compares
    #     - Token set ratio: handles extra/missing words
    #   WRatio picks the highest score from all these methods.
    #
    # Returns: List of tuples: [(match_string, score, index), ...]
    #   - match_string: the matched item from SYMPTOMS_DATA
    #   - score: similarity score 0-100 (100 = exact match)
    #   - index: position in the original list
    #
    # ALTERNATIVES to fuzz.WRatio:
    #   fuzz.ratio        — simple Levenshtein ratio (fast but strict)
    #   fuzz.partial_ratio — best partial substring match
    #   fuzz.token_sort_ratio — order-independent word matching
    #   fuzz.QRatio        — quick ratio (faster, less accurate)
    # -------------------------------------------------------------------------
    matches = process.extract(
        query,
        SYMPTOMS_DATA,
        scorer=fuzz.WRatio,
        limit=5
    )

    # Format results as a readable string for the LLM.
    # Tools MUST return strings — the LLM can't process Python objects.
    if not matches:
        return f"No symptoms found matching '{query}'."

    results = [f"  {i+1}. {match} (similarity: {score:.1f}%)"
               for i, (match, score, _idx) in enumerate(matches)]

    return f"Top matching symptoms for '{query}':\n" + "\n".join(results)


# =============================================================================
# TOOL #2 — Using @tool with Docstring as Description
# =============================================================================
# Same @tool decorator, but demonstrating a different search approach:
# simple case-insensitive substring matching (no fuzzy logic needed).
#
# This is useful when you want EXACT keyword presence, not similarity.
# e.g., "blood" should match "Blood Sugar Fasting" and "Complete Blood Count"
#       but NOT "Glucose Test" (which IS related but doesn't contain "blood").
#
# When to use substring vs fuzzy matching:
#   - Substring: exact keyword must appear → fast, precise, no false positives
#   - Fuzzy: approximate matching → handles typos, synonyms, partial names
# =============================================================================


@tool
def lookup_medical_test(query: str) -> str:
    """Look up medical tests by name using keyword search.
    Use this tool when a user asks about a specific medical test or wants to find
    tests related to a keyword. Input should be a test name or keyword like
    'blood sugar' or 'MRI'. Returns all matching test names."""

    # Case-insensitive substring search:
    # Convert both the query and each test name to lowercase before checking.
    # This way "Blood Sugar" matches "blood sugar", "BLOOD SUGAR", etc.
    query_lower = query.lower()

    matching_tests = [
        test for test in TESTS_DATA
        if query_lower in test.lower()
    ]

    # -------------------------------------------------------------------------
    # List comprehension breakdown (for learning):
    #   [test for test in TESTS_DATA if query_lower in test.lower()]
    #
    #   Equivalent verbose loop:
    #     matching_tests = []
    #     for test in TESTS_DATA:
    #         if query_lower in test.lower():
    #             matching_tests.append(test)
    #
    # Python's `in` operator for strings checks substring presence:
    #   "blood" in "Complete Blood Count".lower()  →  True
    #   "blood" in "Glucose Fasting".lower()       →  False
    # -------------------------------------------------------------------------

    if not matching_tests:
        return f"No medical tests found matching '{query}'."

    # Limit output to 15 results to avoid overwhelming the LLM context window.
    # In production, you'd paginate or let the user refine their search.
    display_tests = matching_tests[:15]
    results = [f"  {i+1}. {test}" for i, test in enumerate(display_tests)]

    header = f"Found {len(matching_tests)} medical test(s) matching '{query}'"
    if len(matching_tests) > 15:
        header += f" (showing first 15 of {len(matching_tests)})"

    return header + ":\n" + "\n".join(results)


# =============================================================================
# METHOD 2: StructuredTool.from_function() — Pydantic Input Schema
# =============================================================================
#
# When your tool needs MULTIPLE inputs with types, defaults, and descriptions,
# the @tool decorator's auto-generated schema may not be enough.
# StructuredTool.from_function() lets you define a Pydantic BaseModel as the
# input schema — giving you full control.
#
# WHY USE PYDANTIC INPUT SCHEMA?
#   1. Multiple input fields with different types
#   2. Optional fields with defaults
#   3. Field descriptions (the LLM reads these to know what to pass)
#   4. Automatic validation (wrong types raise clear errors)
#   5. Complex types (lists, nested models, enums)
#
# HOW IT WORKS:
#   class MyInput(BaseModel):
#       query: str = Field(description="What to search for")
#       limit: int = Field(default=5, description="Max results")
#
#   tool = StructuredTool.from_function(
#       func=my_function,        # The actual function to run
#       name="my_tool",          # Tool name the LLM sees
#       description="...",       # What the LLM reads to decide usage
#       args_schema=MyInput,     # Pydantic model defining inputs
#   )
#
# THE LLM SEES THIS JSON SCHEMA:
#   {
#     "name": "get_diagnosis_info",
#     "description": "Look up diagnosis information...",
#     "parameters": {
#       "type": "object",
#       "properties": {
#         "query": {
#           "type": "string",
#           "description": "The diagnosis name or keyword to search for"
#         },
#         "category": {
#           "type": "string",
#           "description": "Optional category to filter by",
#           "default": null
#         }
#       },
#       "required": ["query"]
#     }
#   }
#
# Notice how "category" is NOT in "required" because it has a default (None).
# The LLM learns: "I must provide query, but category is optional."
# =============================================================================

# Step 1: Define the input schema as a Pydantic model.
# Each field becomes a parameter the LLM can fill in.
# The `description` in Field() is what the LLM reads — make it clear!

class DiagnosisInput(BaseModel):
    """Input schema for the get_diagnosis_info tool.

    Why a Pydantic model instead of plain function args?
      - Field descriptions tell the LLM exactly what to pass
      - Optional fields are properly marked in the JSON schema
      - Automatic type validation (catches errors before your code runs)
      - Self-documenting: the schema IS the documentation
    """
    query: str = Field(
        description="The diagnosis name or keyword to search for. "
                    "Example: 'diabetes', 'hypertension', 'asthma'"
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category to filter results. "
                    "Example: 'endocrine', 'cardiac', 'respiratory'. "
                    "If not provided, searches all categories."
    )


# Step 2: Define the actual function that does the work.
# NOTE: The function signature must match the Pydantic model fields.

def _get_diagnosis_info(query: str, category: Optional[str] = None) -> str:
    """Internal function that searches the diagnosis database.

    This function is wrapped by StructuredTool.from_function() below.
    The underscore prefix (_) is a Python convention meaning "private" —
    users should call the tool, not this function directly.
    """
    query_lower = query.lower()

    # Step 2a: First, do substring matching against diagnosis names.
    matching = [
        diag for diag in DIAGNOSIS_DATA
        if query_lower in diag.lower()
    ]

    # Step 2b: If a category filter was provided, do a secondary filter.
    # Since our diagnosis.json is a simple list of strings (not objects with
    # category fields), we approximate category filtering by checking if
    # the category keyword appears in the diagnosis name.
    #
    # In a real system, diagnoses would have structured fields:
    #   {"name": "Type 2 Diabetes", "category": "endocrine", "icd_code": "E11"}
    # and you'd filter on the category field directly.
    if category:
        category_lower = category.lower()
        # Keep matches that ALSO contain the category keyword
        category_filtered = [
            diag for diag in matching
            if category_lower in diag.lower()
        ]
        # If category filtering removes everything, fall back to unfiltered.
        # This avoids returning empty results when category doesn't match
        # the string format of our simple data.
        if category_filtered:
            matching = category_filtered

    if not matching:
        # Also try fuzzy matching as fallback when exact substring fails.
        # This handles typos like "diabeetes" or partial names like "diab".
        fuzzy_matches = process.extract(
            query, DIAGNOSIS_DATA, scorer=fuzz.WRatio, limit=5
        )
        if fuzzy_matches and fuzzy_matches[0][1] > 60:  # Score > 60% threshold
            results = [f"  {i+1}. {m} (similarity: {s:.1f}%)"
                       for i, (m, s, _) in enumerate(fuzzy_matches)]
            return (f"No exact match for '{query}'. "
                    f"Did you mean:\n" + "\n".join(results))
        return f"No diagnoses found matching '{query}'."

    # Limit to 15 results
    display = matching[:15]
    results = [f"  {i+1}. {diag}" for i, diag in enumerate(display)]

    header = f"Found {len(matching)} diagnosis/diagnoses matching '{query}'"
    if category:
        header += f" (category filter: '{category}')"
    if len(matching) > 15:
        header += f" (showing first 15 of {len(matching)})"

    return header + ":\n" + "\n".join(results)


# Step 3: Create the tool using StructuredTool.from_function()
# This wraps our function + Pydantic schema into a proper LangChain Tool.

get_diagnosis_info = StructuredTool.from_function(
    func=_get_diagnosis_info,
    name="get_diagnosis_info",
    description=(
        "Look up diagnosis information from the medical database. "
        "Use this when a user asks about a specific disease, condition, or diagnosis. "
        "You can optionally filter by medical category. "
        "Input: a diagnosis name/keyword and an optional category."
    ),
    args_schema=DiagnosisInput,
    # return_direct=False  — (default) LLM processes the result before responding.
    #                         Set to True if you want raw tool output sent to user.
)


# =============================================================================
# METHOD 3: BaseTool SUBCLASS (Most Flexible — Not Used Here, But Important)
# =============================================================================
#
# For complex tools that need internal state, async support, caching, or custom
# error handling, you can subclass BaseTool directly. This is the most powerful
# approach but requires more boilerplate.
#
# EXAMPLE — A BaseTool subclass:
#
#   from langchain_core.tools import BaseTool
#   from pydantic import BaseModel, Field
#   from typing import Optional, Type
#
#   class PatientLookupInput(BaseModel):
#       patient_id: str = Field(description="The patient's unique ID")
#       include_history: bool = Field(default=False, description="Include medical history")
#
#   class PatientLookupTool(BaseTool):
#       # --- Class attributes define tool metadata ---
#       name: str = "patient_lookup"
#       description: str = "Look up patient records by ID"
#       args_schema: Type[BaseModel] = PatientLookupInput
#
#       # --- Internal state (not visible to LLM) ---
#       db_connection: Any = None  # Database connection, initialized in __init__
#
#       def _run(self, patient_id: str, include_history: bool = False) -> str:
#           """Synchronous execution — REQUIRED."""
#           # Your actual logic here
#           record = self.db_connection.query(patient_id)
#           if include_history:
#               record["history"] = self.db_connection.get_history(patient_id)
#           return json.dumps(record)
#
#       async def _arun(self, patient_id: str, include_history: bool = False) -> str:
#           """Async execution — OPTIONAL but recommended for I/O-bound tools."""
#           # Same logic but with async DB calls
#           record = await self.db_connection.async_query(patient_id)
#           return json.dumps(record)
#
#   # Usage:
#   tool = PatientLookupTool(db_connection=my_db)
#   result = tool.invoke({"patient_id": "P12345"})
#
# WHEN TO USE BaseTool:
#   - Tool needs a database connection, API client, or other stateful resource
#   - You want both sync (_run) and async (_arun) implementations
#   - You need custom error handling (override handle_tool_error)
#   - You want to add caching logic
#   - The tool has complex initialization
#
# WHEN NOT TO USE BaseTool:
#   - Simple functions → use @tool decorator instead
#   - Just need a Pydantic schema → use StructuredTool.from_function()
#   - Prototyping/learning → keep it simple with @tool
#
# =============================================================================


# =============================================================================
# METHOD 4: API WRAPPER PATTERN (Wrapping External APIs as Tools)
# =============================================================================
#
# In production, many tools are thin wrappers around REST APIs. LangChain
# provides built-in wrappers for common APIs, but you can create your own.
#
# EXAMPLE — Wrapping a drug interaction API:
#
#   import requests
#
#   @tool
#   def check_drug_interactions(drug_names: str) -> str:
#       """Check for interactions between medications.
#       Input: comma-separated drug names like 'aspirin, warfarin'.
#       Returns: known interactions and severity levels."""
#
#       drugs = [d.strip() for d in drug_names.split(",")]
#
#       # Call external API
#       response = requests.get(
#           "https://api.drugbank.com/v1/interactions",
#           params={"drugs": drugs},
#           headers={"Authorization": f"Bearer {API_KEY}"},
#           timeout=10  # Always set timeout for external APIs!
#       )
#
#       if response.status_code != 200:
#           return f"Error checking interactions: {response.status_code}"
#
#       data = response.json()
#       # Format response for LLM consumption
#       interactions = data.get("interactions", [])
#       if not interactions:
#           return f"No known interactions between {', '.join(drugs)}."
#
#       results = []
#       for ix in interactions:
#           results.append(
#               f"  - {ix['drug1']} + {ix['drug2']}: "
#               f"{ix['severity']} — {ix['description']}"
#           )
#       return "Drug Interactions Found:\n" + "\n".join(results)
#
# LANGCHAIN BUILT-IN API WRAPPERS:
#   - WikipediaQueryRun       — search Wikipedia
#   - PubMedQueryRun          — search PubMed medical literature
#   - ArxivQueryRun           — search arXiv papers
#   - DuckDuckGoSearchRun     — web search (no API key needed)
#   - TavilySearchResults     — advanced web search
#   - WolframAlphaQueryRun    — math/science computations
#   - RequestsGetTool         — generic HTTP GET wrapper
#
# EXAMPLE — Using a built-in wrapper:
#   from langchain_community.tools import PubMedQueryRun
#   pubmed_tool = PubMedQueryRun()
#   result = pubmed_tool.invoke("CRISPR cancer therapy 2024")
#
# BEST PRACTICES FOR API WRAPPER TOOLS:
#   1. Always set timeouts (requests.get(..., timeout=10))
#   2. Handle errors gracefully (return error string, don't raise)
#   3. Rate limit your calls (use time.sleep or a semaphore)
#   4. Cache responses when possible (same query → same result)
#   5. Keep tool output concise (LLMs have context limits)
#
# =============================================================================


# =============================================================================
# TOOL COLLECTION — get_medical_tools()
# =============================================================================
# This function returns all tools as a list, making it easy to import and use
# in other files (agents, chains, etc.).
#
# WHY A FUNCTION INSTEAD OF A MODULE-LEVEL LIST?
#   - Explicit is better than implicit (Zen of Python)
#   - Easy to extend later (add tool filtering, conditional tools, etc.)
#   - Clear API: `from 8_tools import get_medical_tools`
#     (In practice, you'd name the file without a number prefix for cleaner imports)
#   - Testable: you can mock this function in tests
# =============================================================================

def get_medical_tools() -> list:
    """
    Return all medical tools as a list.

    Usage:
        tools = get_medical_tools()
        llm_with_tools = llm.bind_tools(tools)

    Returns:
        List of LangChain Tool objects: [search_symptoms, lookup_medical_test,
                                          get_diagnosis_info]
    """
    return [search_symptoms, lookup_medical_test, get_diagnosis_info]


# =============================================================================
# HOW LLMs SEE TOOLS — Understanding Tool Schemas and bind_tools()
# =============================================================================
#
# When you call llm.bind_tools(tools), LangChain:
#   1. Extracts each tool's JSON schema (name, description, parameters)
#   2. Converts them to the LLM provider's tool format:
#      - OpenAI/Groq: "functions" format in the API request
#      - Anthropic: "tools" format
#      - Google: "function_declarations" format
#   3. Sends the schemas alongside the user's message
#
# The LLM then:
#   1. Reads the user's query AND the tool schemas
#   2. Decides: "Should I use a tool? Which one? With what arguments?"
#   3. Returns EITHER:
#      a. A normal text response (no tool needed)
#      b. A tool_call object: {"name": "...", "args": {...}}
#
# ACCESSING TOOL CALLS IN THE RESPONSE:
#   response = llm_with_tools.invoke("find tests for diabetes")
#   response.content           — text content (may be empty if tool is called)
#   response.tool_calls        — list of tool call dicts
#                                [{"name": "...", "args": {...}, "id": "..."}]
#   response.additional_kwargs — raw provider-specific response data
#
# IMPORTANT: bind_tools() does NOT modify the original LLM. It returns a
# NEW runnable with tools bound. The original `llm` is unchanged.
#   llm_with_tools = llm.bind_tools(tools)  # New object
#   llm.invoke(...)             # Still works without tools
#   llm_with_tools.invoke(...)  # This one has tools
#
# TOOL CHOICE — Controlling when the LLM uses tools:
#   llm.bind_tools(tools)                          — LLM decides (default)
#   llm.bind_tools(tools, tool_choice="auto")      — Same as default
#   llm.bind_tools(tools, tool_choice="none")      — Disable tools for this call
#   llm.bind_tools(tools, tool_choice="required")  — MUST call a tool (Groq-supported)
#   llm.bind_tools(tools, tool_choice="search_symptoms")  — Force specific tool
#
# =============================================================================


# =============================================================================
# MAIN — Test and Demonstrate All Tools
# =============================================================================

if __name__ == "__main__":

    # =========================================================================
    # SECTION 1: Inspect Tool Schemas
    # =========================================================================
    # Before running tools, let's look at what the LLM sees — the JSON schemas.
    # Understanding schemas is key to debugging tool-calling agents.
    # =========================================================================

    print("=" * 70)
    print("  8. CUSTOM TOOLS — Medical Tool Calling Demonstration")
    print("=" * 70)

    tools = get_medical_tools()

    print("\n" + "=" * 70)
    print("  SECTION 1: Tool Schemas (What the LLM Sees)")
    print("=" * 70)

    for i, t in enumerate(tools, 1):
        print(f"\n--- Tool {i} ---")
        # .name — The tool name (used by LLM to reference it)
        print(f"  Name:        {t.name}")
        # .description — What the LLM reads to decide when to use this tool
        print(f"  Description: {t.description[:100]}...")
        # .args_schema.schema() — The full JSON schema for the tool's inputs.
        # This is the EXACT structure the LLM uses to construct arguments.
        print(f"  Args Schema: {t.args_schema.model_json_schema()}")
    print()

    # =========================================================================
    # SECTION 2: Test Each Tool Directly
    # =========================================================================
    # Tools are callable — you can invoke them directly with .invoke().
    # This is useful for testing before hooking them up to an LLM.
    #
    # .invoke() vs direct function call:
    #   search_symptoms.invoke({"query": "chest pain"})  ← LangChain way (dict input)
    #   search_symptoms("chest pain")                     ← Also works (shorthand)
    #
    # The .invoke() method:
    #   1. Validates input against args_schema
    #   2. Runs the function
    #   3. Returns the string result
    # =========================================================================

    print("=" * 70)
    print("  SECTION 2: Direct Tool Testing")
    print("=" * 70)

    # --- Test Tool 1: search_symptoms (fuzzy matching) ---
    print("\n--- Test: search_symptoms('chest pain') ---")
    result = search_symptoms.invoke({"query": "chest pain"})
    print(result)

    # --- Test Tool 2: lookup_medical_test (keyword search) ---
    print("\n--- Test: lookup_medical_test('blood sugar') ---")
    result = lookup_medical_test.invoke({"query": "blood sugar"})
    print(result)

    # --- Test Tool 3: get_diagnosis_info (structured input with category) ---
    print("\n--- Test: get_diagnosis_info(query='diabetes', category='endocrine') ---")
    result = get_diagnosis_info.invoke({"query": "diabetes", "category": "endocrine"})
    print(result)

    print("\n--- Test: get_diagnosis_info(query='diabetes') [no category] ---")
    result = get_diagnosis_info.invoke({"query": "diabetes"})
    print(result)

    # =========================================================================
    # SECTION 3: Bind Tools to LLM and Invoke
    # =========================================================================
    # This is the real magic — giving the LLM the ABILITY to call tools.
    #
    # Flow:
    #   1. bind_tools() → creates an LLM that knows about our tools
    #   2. invoke() with a query → LLM decides which tool(s) to call
    #   3. response.tool_calls → inspect the LLM's tool call decisions
    #
    # NOTE: The LLM does NOT execute the tools. It only returns a
    # structured request saying "I want to call X with args Y."
    # In a full agent loop (next lesson), your code would:
    #   1. Extract tool_calls from the response
    #   2. Execute each tool
    #   3. Feed results back to the LLM
    #   4. LLM generates final answer
    # =========================================================================

    print("\n" + "=" * 70)
    print("  SECTION 3: LLM Tool Binding (bind_tools)")
    print("=" * 70)

    # Step 1: Bind tools to the LLM.
    # This returns a NEW runnable — the original `llm` is NOT modified.
    llm_with_tools = llm.bind_tools(tools)

    # Step 2: Ask a question that should trigger a tool call.
    query = "What medical tests are available for checking blood sugar levels?"
    print(f"\n  Query: \"{query}\"")
    print("  Sending to LLM with bound tools...\n")

    response = llm_with_tools.invoke(query)

    # Step 3: Inspect the response.
    # The response is an AIMessage with possible tool_calls.
    print(f"  Response type: {type(response).__name__}")
    print(f"  Content: {response.content[:200] if response.content else '(empty — tool call instead)'}")

    # Step 4: Check for tool calls.
    # response.tool_calls is a list of dicts, each with:
    #   - "name": which tool to call
    #   - "args": the arguments to pass
    #   - "id": unique ID for this specific call (used to match results)
    if response.tool_calls:
        print(f"\n  Tool calls ({len(response.tool_calls)}):")
        for tc in response.tool_calls:
            print(f"    - Tool:  {tc['name']}")
            print(f"      Args:  {tc['args']}")
            print(f"      ID:    {tc['id']}")
    else:
        print("\n  No tool calls — LLM answered directly.")
        print("  (This can happen if the LLM thinks it knows the answer already)")

    # =========================================================================
    # BONUS: Try another query that might trigger a different tool
    # =========================================================================
    query2 = "I have been experiencing sharp chest pain and shortness of breath"
    print(f"\n  Query 2: \"{query2}\"")
    response2 = llm_with_tools.invoke(query2)

    if response2.tool_calls:
        print(f"  Tool calls ({len(response2.tool_calls)}):")
        for tc in response2.tool_calls:
            print(f"    - Tool: {tc['name']}, Args: {tc['args']}")
    else:
        print(f"  No tool calls. Content: {response2.content[:150]}...")

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 70)
    print("  SUMMARY — Key Takeaways")
    print("=" * 70)
    print("""
    1. TOOLS = Python functions with metadata (name, description, schema)
    2. The LLM sees the JSON schema, NOT your Python code
    3. Good descriptions are CRITICAL — they're the LLM's "instruction manual"
    4. @tool decorator is simplest; StructuredTool for Pydantic inputs
    5. bind_tools() gives the LLM tool awareness (doesn't execute tools)
    6. response.tool_calls tells you WHAT the LLM wants to call
    7. YOUR CODE must execute the tool and feed results back

    Next: In the agent lesson, we'll close the loop — the agent will
    automatically execute tool calls and feed results back to the LLM!
    """)
