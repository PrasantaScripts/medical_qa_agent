"""
=============================================================================
QUERY LOGGER — Full Pipeline Observability for the Medical RAG Agent
=============================================================================

PURPOSE:
    This module gives you FULL VISIBILITY into what happens inside each query.
    When you ask the agent a question, dozens of things happen invisibly:
    LLM calls, tool executions, FAISS retrievals, token consumption, etc.

    This module captures ALL of it and presents it two ways:
      1. TERMINAL DISPLAY — Beautiful ANSI-colored pipeline log after each query
      2. JSON FILE LOG — Structured JSONL file for later analysis

THREE COMPONENTS:
    ┌──────────────────────────────────────────────────────────────────┐
    │  1. QueryTracer (LangChain Callback Handler)                    │
    │     - Hooks into LangChain's callback system                    │
    │     - Captures EVERY event: LLM calls, tool runs, retrievals   │
    │     - Tracks tokens, timings, inputs/outputs                    │
    │                                                                  │
    │  2. display_query_log(tracer) (Terminal Display)                 │
    │     - Formats captured data into pretty ANSI terminal output    │
    │     - Shows step-by-step pipeline with timings and tokens       │
    │     - Includes token summary table                               │
    │                                                                  │
    │  3. FileLogger (JSON Log Writer)                                 │
    │     - Writes one JSON line per query to a .jsonl file           │
    │     - One file per session: logs/session_{id}_{date}.jsonl      │
    │     - Contains full pipeline data for offline analysis          │
    └──────────────────────────────────────────────────────────────────┘

HOW LANGCHAIN CALLBACKS WORK:
    LangChain has a "callback" system — you can pass a handler object
    that gets notified whenever something happens in the pipeline:

      on_chat_model_start  → LLM is about to be called
      on_llm_end           → LLM returned a response
      on_retriever_start   → Retriever (FAISS) is searching
      on_retriever_end     → Retriever returned documents
      on_tool_start        → A tool function is about to execute
      on_tool_end          → A tool returned its result
      on_tool_error        → A tool raised an exception
      on_agent_action      → Agent decided to take an action
      on_agent_finish      → Agent is done (final answer ready)
      on_chain_error       → Any chain-level error occurred

    You pass your handler via the config dict:
      agent.invoke(input, config={"callbacks": [my_handler]})

    LangChain AUTOMATICALLY propagates callbacks to ALL sub-components:
    the AgentExecutor, the tools, the RAG chain's retriever, every LLM call.
    You don't need to wire anything up — one config, full visibility.

HOW TIMING WORKS:
    Each callback receives a `run_id` (UUID) that uniquely identifies
    that specific operation. We store the start time keyed by run_id
    in on_*_start, then calculate duration in the matching on_*_end.

    run_id links:
      on_chat_model_start(run_id=X) ←→ on_llm_end(run_id=X)
      on_tool_start(run_id=X)       ←→ on_tool_end(run_id=X)
      on_retriever_start(run_id=X)  ←→ on_retriever_end(run_id=X)

RUN:
    This file is not meant to be run directly. It's imported by 10_main.py.
    See 10_main.py for how QueryTracer and FileLogger are integrated.

=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
# time         — For high-precision timing with perf_counter()
# json         — For writing structured JSON logs
# os           — For creating the logs directory
# datetime     — For timestamps in log entries
# typing       — Type hints for clarity and editor support
# pathlib      — Cross-platform file path handling
# uuid         — run_id type (LangChain passes UUIDs to callbacks)
#
# BaseCallbackHandler — The LangChain base class we subclass.
#   It defines empty methods for every callback event. We override
#   only the ones we care about. This is the "Template Method" pattern:
#   the framework calls these methods at the right time, we just fill them in.
#
# LLMResult    — The structured response from an LLM call. Contains:
#   .generations  — List of generation lists (nested for batch calls)
#   .llm_output   — Provider-specific metadata (token counts, model info)
# =============================================================================

import time
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence
from pathlib import Path
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document


# =============================================================================
# ANSI COLOR CONSTANTS — Same palette as 10_main.py for visual consistency
# =============================================================================
# We define our own here so query_logger.py is self-contained (no circular
# imports with 10_main.py). Could also extract to a shared colors.py, but
# for a learning project, duplication is clearer than indirection.
# =============================================================================

GREEN  = "\033[32m"
BLUE   = "\033[34m"
YELLOW = "\033[33m"
RED    = "\033[31m"
CYAN   = "\033[36m"
MAGENTA = "\033[35m"
WHITE  = "\033[37m"
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"


# =============================================================================
# =============================================================================
#
#       COMPONENT 1: QueryTracer — Custom LangChain Callback Handler
#
# =============================================================================
# =============================================================================
# This is the HEART of the logging system. It subclasses BaseCallbackHandler
# and overrides callback methods to capture events as they happen.
#
# LIFECYCLE OF A TYPICAL QUERY:
#   1. on_chat_model_start  → Agent LLM decides what to do
#   2. on_llm_end           → Agent decides: "call search_medical_knowledge"
#   3. on_tool_start        → Tool starts executing
#   4. on_retriever_start   → Inside the tool, FAISS begins searching
#   5. on_retriever_end     → FAISS returns documents
#   6. on_chat_model_start  → RAG LLM generates answer from docs
#   7. on_llm_end           → RAG answer ready
#   8. on_tool_end          → Tool returns its result to the agent
#   9. on_chat_model_start  → Agent LLM synthesizes final response
#  10. on_llm_end           → Final response generated
#  11. on_agent_finish      → Agent loop complete
#
# Each event is stored as a "step" dict in self.steps[].
# Aggregate counters (total_tokens, total_llm_calls, etc.) are updated
# as events come in, so they're always current.
# =============================================================================


class QueryTracer(BaseCallbackHandler):
    """
    Custom LangChain callback handler that captures every pipeline event
    during a single query for logging and display.

    Usage:
        tracer = QueryTracer()  # Create fresh for each query
        result = agent.invoke(input, config={"callbacks": [tracer]})
        display_query_log(tracer)  # Show the captured data

    The tracer is STATEFUL — it accumulates data across all events in one
    query. Create a NEW tracer for each query to avoid mixing data.

    Attributes:
        steps (list):          Ordered list of step dicts (one per event)
        total_input_tokens:    Sum of input/prompt tokens across all LLM calls
        total_output_tokens:   Sum of output/completion tokens across all LLM calls
        total_llm_calls:       Count of LLM invocations
        total_tool_calls:      Count of tool executions
        query_start_time:      time.perf_counter() when the tracer was created
        query_end_time:        Set when on_agent_finish is called
        llm_call_details:      Per-LLM-call token breakdown (for the summary table)
        errors:                List of error messages captured during the query
    """

    def __init__(self):
        """
        Initialize a fresh QueryTracer.

        Called once per query. All counters start at zero, all lists empty.
        query_start_time is set immediately so total elapsed time is accurate.
        """
        super().__init__()

        # --- Step tracking ---
        # Each step is a dict with: step_number, type, name, input, output,
        # start_time, duration_ms, metadata
        self.steps: List[Dict[str, Any]] = []

        # --- Token counters ---
        # These accumulate across ALL LLM calls in the query.
        # A typical query has 2-3 LLM calls: agent decision, RAG answer, final response.
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0

        # --- Call counters ---
        self.total_llm_calls: int = 0
        self.total_tool_calls: int = 0

        # --- Timing ---
        # perf_counter() is the most accurate timer for measuring durations.
        # It's monotonic (always increases) and has nanosecond resolution.
        # time.time() can jump backwards if the system clock is adjusted.
        self.query_start_time: float = time.perf_counter()
        self.query_end_time: Optional[float] = None

        # --- Start time tracking ---
        # Maps run_id → start_time so we can calculate duration in on_*_end.
        # run_id is a UUID that LangChain assigns to each operation.
        # It's the LINK between on_*_start and on_*_end callbacks.
        self._start_times: Dict[str, float] = {}

        # --- Per-LLM-call details for the summary table ---
        # Each entry: {"name": "Agent #1", "input_tokens": N, "output_tokens": N}
        self.llm_call_details: List[Dict[str, Any]] = []

        # --- Error tracking ---
        self.errors: List[str] = []

        # --- Internal counter for step numbering ---
        self._step_counter: int = 0

    # =========================================================================
    # HELPER: _add_step — Adds a step to the steps list
    # =========================================================================
    # Every callback that records an event calls this helper.
    # It assigns a step number and stores the step dict.
    # =========================================================================

    def _add_step(
        self,
        step_type: str,
        name: str,
        input_text: str = "",
        output_text: str = "",
        duration_ms: float = 0.0,
        metadata: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Add a step to the ordered step list.

        Args:
            step_type: One of "llm_call", "tool_call", "retriever", "agent_decision", "error"
            name: Human-readable name (e.g., "ChatGroq", "search_medical_knowledge")
            input_text: The input sent to this component (truncated for display)
            output_text: The output received (truncated for display)
            duration_ms: How long this step took in milliseconds
            metadata: Extra data (token counts, doc scores, model params, etc.)

        Returns:
            The step dict that was added (in case caller wants to modify it).
        """
        self._step_counter += 1
        step = {
            "step_number": self._step_counter,
            "type": step_type,
            "name": name,
            "input": input_text[:500] if input_text else "",      # Truncate for sanity
            "output": output_text[:500] if output_text else "",
            "start_time": time.perf_counter(),
            "duration_ms": round(duration_ms, 1),
            "metadata": metadata or {},
        }
        self.steps.append(step)
        return step

    # =========================================================================
    # HELPER: _truncate — Shorten strings for display
    # =========================================================================

    def _truncate(self, text: str, max_len: int = 100) -> str:
        """Truncate a string and add '...' if it exceeds max_len."""
        text = str(text).replace("\n", " ").strip()
        if len(text) > max_len:
            return text[:max_len - 3] + "..."
        return text

    # =========================================================================
    # CALLBACK: on_chat_model_start — LLM is about to be called
    # =========================================================================
    # Fired BEFORE every LLM invocation. We capture:
    #   - Which model (from serialized dict or kwargs)
    #   - The messages being sent (system + human + tool results)
    #   - Start time (for duration calculation in on_llm_end)
    #
    # Parameters from LangChain:
    #   serialized: Dict with model class info (e.g., {"name": "ChatGroq"})
    #   messages:   List of message lists (batched calls have multiple lists)
    #   run_id:     UUID unique to this specific LLM call
    #   kwargs:     Extra params (temperature, model name, etc.)
    # =========================================================================

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when an LLM call begins. Records start time and model info."""
        # Store start time keyed by run_id string (UUIDs aren't hashable in all contexts)
        self._start_times[str(run_id)] = time.perf_counter()

        # Extract model name from serialized dict or kwargs
        # Different LangChain versions put this in different places, so we check both.
        model_name = (
            kwargs.get("invocation_params", {}).get("model", "")
            or kwargs.get("invocation_params", {}).get("model_name", "")
            or serialized.get("kwargs", {}).get("model", "")
            or serialized.get("name", "Unknown LLM")
        )

        # Count message tokens approximately by character count
        # (Real token count comes from the API response in on_llm_end)
        msg_preview = ""
        if messages and messages[0]:
            # Get the last human/user message as a preview of what was sent
            last_msgs = messages[0]
            for msg in reversed(last_msgs):
                if hasattr(msg, "content") and msg.content:
                    msg_preview = self._truncate(str(msg.content), 150)
                    break

        self._add_step(
            step_type="llm_call",
            name=str(model_name),
            input_text=msg_preview,
            metadata={"model": str(model_name), "status": "started"},
        )

    # =========================================================================
    # CALLBACK: on_llm_end — LLM has returned a response
    # =========================================================================
    # Fired AFTER every LLM invocation. This is where we get token counts.
    #
    # Token extraction is tricky because different providers return usage
    # data in different places. We try THREE sources with fallbacks:
    #
    #   Source 1: response.llm_output["token_usage"]
    #     → Groq, OpenAI put token counts here
    #     → {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}
    #
    #   Source 2: response.generations[0][0].message.usage_metadata
    #     → Some providers populate this newer LangChain field
    #     → {"input_tokens": N, "output_tokens": N, "total_tokens": N}
    #
    #   Source 3: response.generations[0][0].message.response_metadata
    #     → Fallback: sometimes contains token_usage nested inside
    #
    # If none of these have data, we record 0 tokens (the API didn't report them).
    # =========================================================================

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when an LLM call completes. Extracts tokens and duration."""
        # Calculate duration from stored start time
        start = self._start_times.pop(str(run_id), None)
        duration_ms = (time.perf_counter() - start) * 1000 if start else 0.0

        # --- Extract token counts (try 3 sources) ---
        input_tokens = 0
        output_tokens = 0

        # Source 1: llm_output (most common for Groq/OpenAI)
        if response.llm_output:
            token_usage = response.llm_output.get("token_usage", {})
            input_tokens = token_usage.get("prompt_tokens", 0) or 0
            output_tokens = token_usage.get("completion_tokens", 0) or 0

        # Source 2: usage_metadata on the message object (newer LangChain)
        if input_tokens == 0 and response.generations:
            try:
                gen = response.generations[0][0]
                if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                    usage = gen.message.usage_metadata
                    if usage:
                        input_tokens = usage.get("input_tokens", 0) or 0
                        output_tokens = usage.get("output_tokens", 0) or 0
            except (IndexError, AttributeError):
                pass

        # Source 3: response_metadata (last resort fallback)
        if input_tokens == 0 and response.generations:
            try:
                gen = response.generations[0][0]
                if hasattr(gen, "message") and hasattr(gen.message, "response_metadata"):
                    meta = gen.message.response_metadata or {}
                    token_usage = meta.get("token_usage", {})
                    input_tokens = token_usage.get("prompt_tokens", 0) or 0
                    output_tokens = token_usage.get("completion_tokens", 0) or 0
            except (IndexError, AttributeError):
                pass

        # Update running totals
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_llm_calls += 1

        # Extract the actual response text
        output_text = ""
        if response.generations and response.generations[0]:
            gen = response.generations[0][0]
            if hasattr(gen, "text"):
                output_text = gen.text
            elif hasattr(gen, "message") and hasattr(gen.message, "content"):
                output_text = str(gen.message.content)

        # Determine the call label for the summary table
        # (e.g., "Agent #1", "RAG", "Agent #2")
        call_label = f"LLM #{self.total_llm_calls}"

        # Save per-call details for the token summary table
        self.llm_call_details.append({
            "name": call_label,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "duration_ms": round(duration_ms, 1),
        })

        # Update the last step (which was created in on_chat_model_start)
        # Find the most recent llm_call step that's still "started"
        for step in reversed(self.steps):
            if step["type"] == "llm_call" and step["metadata"].get("status") == "started":
                step["output"] = self._truncate(output_text, 200)
                step["duration_ms"] = round(duration_ms, 1)
                step["metadata"].update({
                    "status": "completed",
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                })
                break

    # =========================================================================
    # CALLBACK: on_retriever_start — FAISS retriever is searching
    # =========================================================================
    # Fired when any retriever (in our case, FAISS) begins a search.
    # We capture the search query so we can see what was actually searched.
    # =========================================================================

    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when a retriever starts searching. Records the query."""
        self._start_times[str(run_id)] = time.perf_counter()

        self._add_step(
            step_type="retriever",
            name="FAISS Retrieval",
            input_text=query,
            metadata={"status": "started"},
        )

    # =========================================================================
    # CALLBACK: on_retriever_end — Retriever returned documents
    # =========================================================================
    # Fired when the retriever returns its results. We capture:
    #   - Number of documents retrieved
    #   - Preview of each document's content
    #   - Document metadata (category, source, etc.)
    #
    # The `documents` parameter is a list of LangChain Document objects,
    # each with .page_content (str) and .metadata (dict).
    # =========================================================================

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when a retriever returns documents. Records results."""
        start = self._start_times.pop(str(run_id), None)
        duration_ms = (time.perf_counter() - start) * 1000 if start else 0.0

        # Build a summary of retrieved documents
        doc_summaries = []
        for i, doc in enumerate(documents):
            summary = self._truncate(doc.page_content, 80)
            meta = doc.metadata if doc.metadata else {}
            doc_summaries.append({
                "index": i + 1,
                "preview": summary,
                "metadata": {k: str(v) for k, v in meta.items()},
            })

        # Update the retriever step
        for step in reversed(self.steps):
            if step["type"] == "retriever" and step["metadata"].get("status") == "started":
                step["output"] = f"Retrieved {len(documents)} documents"
                step["duration_ms"] = round(duration_ms, 1)
                step["metadata"].update({
                    "status": "completed",
                    "doc_count": len(documents),
                    "documents": doc_summaries,
                })
                break

    # =========================================================================
    # CALLBACK: on_tool_start — A tool is about to execute
    # =========================================================================
    # Fired before any tool function runs. We capture the tool name
    # and the input query/arguments being passed to it.
    # =========================================================================

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when a tool begins execution."""
        self._start_times[str(run_id)] = time.perf_counter()

        tool_name = serialized.get("name", "Unknown Tool")

        self._add_step(
            step_type="tool_call",
            name=str(tool_name),
            input_text=str(input_str),
            metadata={"status": "started"},
        )
        self.total_tool_calls += 1

    # =========================================================================
    # CALLBACK: on_tool_end — Tool returned its result
    # =========================================================================
    # Fired after a tool function returns. We capture the output
    # (truncated) and calculate duration.
    # =========================================================================

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when a tool completes. Records output and duration."""
        start = self._start_times.pop(str(run_id), None)
        duration_ms = (time.perf_counter() - start) * 1000 if start else 0.0

        # Update the tool step
        for step in reversed(self.steps):
            if step["type"] == "tool_call" and step["metadata"].get("status") == "started":
                step["output"] = self._truncate(str(output), 300)
                step["duration_ms"] = round(duration_ms, 1)
                step["metadata"]["status"] = "completed"
                break

    # =========================================================================
    # CALLBACK: on_tool_error — Tool raised an exception
    # =========================================================================

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when a tool raises an error."""
        error_msg = f"Tool error: {str(error)[:200]}"
        self.errors.append(error_msg)

        self._add_step(
            step_type="error",
            name="Tool Error",
            output_text=error_msg,
        )

    # =========================================================================
    # CALLBACK: on_agent_action — Agent decided on an action
    # =========================================================================
    # Fired when the agent decides which tool to call and with what input.
    # This captures the agent's REASONING — what it decided to do and why.
    # =========================================================================

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when the agent decides on an action (tool call)."""
        self._add_step(
            step_type="agent_decision",
            name=f"→ Call {action.tool}",
            input_text=self._truncate(str(action.tool_input), 150),
            metadata={"tool": action.tool, "log": self._truncate(action.log, 200)},
        )

    # =========================================================================
    # CALLBACK: on_agent_finish — Agent has produced a final answer
    # =========================================================================

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when the agent produces its final answer."""
        self.query_end_time = time.perf_counter()

        self._add_step(
            step_type="agent_decision",
            name="Agent Finished",
            output_text=self._truncate(
                finish.return_values.get("output", ""), 200
            ),
        )

    # =========================================================================
    # CALLBACK: on_chain_error — A chain raised an error
    # =========================================================================

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """Called when any chain raises an error."""
        error_msg = f"Chain error: {str(error)[:200]}"
        self.errors.append(error_msg)

        self._add_step(
            step_type="error",
            name="Chain Error",
            output_text=error_msg,
        )

    # =========================================================================
    # PROPERTY: total_time_ms — Total elapsed time for the query
    # =========================================================================

    @property
    def total_time_ms(self) -> float:
        """Total elapsed time from tracer creation to agent finish (or now)."""
        end = self.query_end_time or time.perf_counter()
        return (end - self.query_start_time) * 1000

    # =========================================================================
    # METHOD: to_dict — Convert all captured data to a serializable dict
    # =========================================================================
    # Used by FileLogger to write JSON. Also useful for debugging.
    # =========================================================================

    def to_dict(self) -> Dict[str, Any]:
        """Convert captured trace data to a JSON-serializable dictionary."""
        return {
            "total_time_ms": round(self.total_time_ms, 1),
            "total_tokens": {
                "input": self.total_input_tokens,
                "output": self.total_output_tokens,
                "total": self.total_input_tokens + self.total_output_tokens,
            },
            "llm_calls": self.total_llm_calls,
            "tool_calls": self.total_tool_calls,
            "steps": self.steps,
            "llm_call_details": self.llm_call_details,
            "errors": self.errors,
        }


# =============================================================================
# =============================================================================
#
#       COMPONENT 2: display_query_log — Terminal Display Function
#
# =============================================================================
# =============================================================================
# Takes a QueryTracer and renders its captured data as a beautiful
# ANSI-colored terminal output with box-drawing characters.
#
# BOX-DRAWING CHARACTERS:
#   ┌ ─ ┐    Top corners and horizontal line
#   │        Vertical line
#   ├ ┤      T-junctions (left/right)
#   └ ┘      Bottom corners
#   ┬ ┴ ┼    More T-junctions and crossings
#
#   These are standard Unicode characters — they work on all modern terminals.
#   On very old terminals (Windows cmd.exe pre-Win10), they might show as '?'.
# =============================================================================


def display_query_log(tracer: QueryTracer) -> None:
    """
    Display a detailed, color-coded pipeline log in the terminal.

    Shows every step the agent took: LLM calls, tool executions,
    FAISS retrievals — with timings, token counts, and previews.

    Args:
        tracer: A QueryTracer instance that captured events for one query.
    """

    # --- Calculate totals ---
    total_time_s = tracer.total_time_ms / 1000
    total_tokens = tracer.total_input_tokens + tracer.total_output_tokens

    # =========================================================================
    # HEADER — Summary line
    # =========================================================================
    box_width = 65

    print()
    print(f"{MAGENTA}┌{'─' * box_width}┐{RESET}")
    print(f"{MAGENTA}│{BOLD}  📊 Query Pipeline Log{RESET}{MAGENTA}{' ' * (box_width - 23)}│{RESET}")
    print(f"{MAGENTA}├{'─' * box_width}┤{RESET}")

    # Summary stats line
    summary = (
        f"  Total: {total_time_s:.2f}s  │  "
        f"LLM Calls: {tracer.total_llm_calls}  │  "
        f"Tool Calls: {tracer.total_tool_calls}"
    )
    print(f"{MAGENTA}│{CYAN}{summary}{' ' * (box_width - len(summary))}│{RESET}")

    # Token summary line
    token_line = (
        f"  Tokens: {tracer.total_input_tokens:,} in + "
        f"{tracer.total_output_tokens:,} out = "
        f"{total_tokens:,} total"
    )
    print(f"{MAGENTA}│{CYAN}{token_line}{' ' * (box_width - len(token_line))}│{RESET}")
    print(f"{MAGENTA}├{'─' * box_width}┤{RESET}")

    # =========================================================================
    # STEP-BY-STEP LOG
    # =========================================================================
    # Each step gets an icon based on its type:
    #   🤖 = LLM call
    #   🔧 = Tool call
    #   🔍 = Retriever (FAISS search)
    #   🧠 = Agent decision
    #   ❌ = Error
    # =========================================================================

    # Icons for each step type
    # (Using emoji — works on most modern terminals. On older systems,
    #  these might show as squares. Could use ASCII fallbacks like [LLM].)
    STEP_ICONS = {
        "llm_call": "🤖",
        "tool_call": "🔧",
        "retriever": "🔍",
        "agent_decision": "🧠",
        "error": "❌",
    }

    # Colors for each step type
    STEP_COLORS = {
        "llm_call": CYAN,
        "tool_call": YELLOW,
        "retriever": GREEN,
        "agent_decision": BLUE,
        "error": RED,
    }

    print(f"{MAGENTA}│{RESET}")

    for step in tracer.steps:
        icon = STEP_ICONS.get(step["type"], "•")
        color = STEP_COLORS.get(step["type"], WHITE)
        duration = step["duration_ms"]
        meta = step["metadata"]

        # --- Step header line: icon, type, name, duration ---
        # Format duration nicely: <1000ms show as Xms, ≥1000ms show as X.Xs
        if duration >= 1000:
            dur_str = f"{duration / 1000:.1f}s"
        else:
            dur_str = f"{duration:.0f}ms"

        step_header = f"  Step {step['step_number']} │ {icon} {step['name']}"
        dur_padded = f"{dur_str:>8}"
        header_display = f"{step_header}  {dur_padded}"

        # Pad to box width
        pad = box_width - len(f"  Step {step['step_number']} │ {icon} {step['name']}  {dur_padded}")
        if pad < 0:
            pad = 0
        print(f"{MAGENTA}│{color}{BOLD}{step_header}{RESET}{color}{'.' * pad}{dur_padded}{MAGENTA}│{RESET}")

        # --- Step details based on type ---

        if step["type"] == "llm_call":
            # Show model, tokens, and output preview
            model = meta.get("model", "")
            if model:
                _print_detail(f"Model: {model}", color, box_width)

            input_tok = meta.get("input_tokens", 0)
            output_tok = meta.get("output_tokens", 0)
            if input_tok or output_tok:
                _print_detail(
                    f"Tokens: {input_tok:,} in → {output_tok:,} out",
                    color, box_width
                )

            if step["output"]:
                _print_detail(
                    f"Output: {step['output'][:80]}{'...' if len(step['output']) > 80 else ''}",
                    color, box_width
                )

        elif step["type"] == "tool_call":
            # Show input query
            if step["input"]:
                _print_detail(f"Input: \"{step['input'][:80]}\"", color, box_width)
            if step["output"]:
                _print_detail(
                    f"Output: {step['output'][:80]}{'...' if len(step['output']) > 80 else ''}",
                    color, box_width
                )

        elif step["type"] == "retriever":
            # Show query and retrieved documents
            if step["input"]:
                _print_detail(f"Query: \"{step['input'][:80]}\"", color, box_width)

            doc_count = meta.get("doc_count", 0)
            docs = meta.get("documents", [])
            if docs:
                _print_detail(f"Retrieved {doc_count} documents:", color, box_width)
                for doc in docs[:4]:  # Show max 4 docs
                    doc_meta = doc.get("metadata", {})
                    meta_str = ""
                    if doc_meta:
                        # Show first 2 metadata fields
                        meta_parts = [f"{k}={v}" for k, v in list(doc_meta.items())[:2]]
                        meta_str = f" [{', '.join(meta_parts)}]"
                    _print_detail(
                        f"  {doc['index']}. \"{doc['preview'][:60]}\"{meta_str}",
                        color, box_width,
                    )

        elif step["type"] == "agent_decision":
            if step["input"]:
                _print_detail(f"Input: {step['input'][:80]}", color, box_width)
            if step["output"]:
                _print_detail(f"Result: {step['output'][:80]}", color, box_width)

        elif step["type"] == "error":
            _print_detail(step["output"], RED, box_width)

        # Blank line between steps
        print(f"{MAGENTA}│{RESET}")

    # =========================================================================
    # TOKEN SUMMARY TABLE
    # =========================================================================
    if tracer.llm_call_details:
        print(f"{MAGENTA}├{'─' * box_width}┤{RESET}")
        print(f"{MAGENTA}│{BOLD}  📈 Token Summary{RESET}{MAGENTA}{' ' * (box_width - 18)}│{RESET}")

        # Table header
        _print_detail("┌──────────────┬─────────┬──────────┬─────────┐", CYAN, box_width)
        _print_detail("│ LLM Call     │ Input   │ Output   │ Total   │", CYAN, box_width)
        _print_detail("├──────────────┼─────────┼──────────┼─────────┤", CYAN, box_width)

        # Table rows
        for detail in tracer.llm_call_details:
            name = detail["name"][:12].ljust(12)
            inp = str(detail["input_tokens"]).rjust(7)
            out = str(detail["output_tokens"]).rjust(8)
            total = str(detail["input_tokens"] + detail["output_tokens"]).rjust(7)
            _print_detail(f"│ {name} │ {inp} │ {out} │ {total} │", CYAN, box_width)

        # Total row
        _print_detail("├──────────────┼─────────┼──────────┼─────────┤", CYAN, box_width)
        total_in = str(tracer.total_input_tokens).rjust(7)
        total_out = str(tracer.total_output_tokens).rjust(8)
        grand_total = str(tracer.total_input_tokens + tracer.total_output_tokens).rjust(7)
        _print_detail(
            f"│ {'TOTAL'.ljust(12)} │ {total_in} │ {total_out} │ {grand_total} │",
            CYAN, box_width,
        )
        _print_detail("└──────────────┴─────────┴──────────┴─────────┘", CYAN, box_width)

    # =========================================================================
    # ERRORS (if any)
    # =========================================================================
    if tracer.errors:
        print(f"{MAGENTA}├{'─' * box_width}┤{RESET}")
        print(f"{MAGENTA}│{RED}{BOLD}  ⚠ Errors{RESET}{MAGENTA}{' ' * (box_width - 10)}│{RESET}")
        for err in tracer.errors:
            _print_detail(err[:60], RED, box_width)

    # =========================================================================
    # FOOTER
    # =========================================================================
    print(f"{MAGENTA}└{'─' * box_width}┘{RESET}")
    print()


def _print_detail(text: str, color: str, box_width: int) -> None:
    """
    Print a detail line inside the box, padded to box_width.

    Helper to keep the box-drawing alignment consistent.
    Each line starts with │, has content, padding, and ends with │.

    Args:
        text:      The content text to display
        color:     ANSI color code for the text
        box_width: Width of the containing box
    """
    # We use visible_len to handle cases where the text has no ANSI codes.
    # The actual printed width is what matters for padding.
    padded = f"  {text}"
    # Calculate padding needed (account for the "  " prefix)
    remaining = box_width - len(padded)
    if remaining < 0:
        # Text too long — truncate
        padded = padded[:box_width - 3] + "..."
        remaining = 0
    print(f"{MAGENTA}│{color}{padded}{' ' * remaining}{MAGENTA}│{RESET}")


# =============================================================================
# COMPACT SUMMARY — One-line summary for non-debug mode
# =============================================================================

def format_compact_summary(tracer: QueryTracer) -> str:
    """
    Format a compact one-line summary of the query pipeline.

    Shown after every query when debug mode is OFF.
    Example: "⚡ 3.4s │ 1,669 tokens │ 2 LLM calls │ 1 tool call"

    Args:
        tracer: A QueryTracer instance with captured data.

    Returns:
        A formatted string (with ANSI colors) for display.
    """
    total_time_s = tracer.total_time_ms / 1000
    total_tokens = tracer.total_input_tokens + tracer.total_output_tokens

    # Pluralize properly: "1 tool call" vs "2 tool calls"
    tool_word = "tool call" if tracer.total_tool_calls == 1 else "tool calls"
    llm_word = "LLM call" if tracer.total_llm_calls == 1 else "LLM calls"

    return (
        f"{DIM}  ⚡ {total_time_s:.1f}s │ "
        f"{total_tokens:,} tokens │ "
        f"{tracer.total_llm_calls} {llm_word} │ "
        f"{tracer.total_tool_calls} {tool_word}{RESET}"
    )


# =============================================================================
# =============================================================================
#
#       COMPONENT 3: FileLogger — JSON Log Writer
#
# =============================================================================
# =============================================================================
# Writes structured JSON logs to disk. One file per session, one JSON line
# per query. Uses JSONL (JSON Lines) format — each line is a valid JSON object.
#
# WHY JSONL (not a single JSON array)?
#   - Can append without reading the whole file (just add a line)
#   - Each line is independently parseable (no broken file if crash mid-write)
#   - Easy to process line-by-line with streaming tools
#   - Standard format: supported by jq, pandas, BigQuery, etc.
#
# File naming: logs/session_{session_id_first8chars}_{date}.jsonl
# Example:    logs/session_a15c4cd0_2026-03-18.jsonl
# =============================================================================


class FileLogger:
    """
    Writes structured JSON logs for each query to a .jsonl file.

    One FileLogger instance per session. Each call to log_query() appends
    one JSON line to the session's log file.

    Usage:
        logger = FileLogger(session_id="a15c4cd0-...")
        # ... after each query:
        logger.log_query(
            query="What is diabetes?",
            response="Diabetes is...",
            tracer=tracer,
        )

    The logs/ directory is created automatically if it doesn't exist.

    Attributes:
        session_id: The session UUID string
        log_dir:    Path to the logs/ directory
        log_file:   Path to this session's .jsonl file
    """

    def __init__(self, session_id: str, log_dir: Optional[str] = None):
        """
        Initialize the FileLogger for a given session.

        Args:
            session_id: The session UUID string.
            log_dir:    Optional override for the logs directory path.
                        Defaults to PROJECT_ROOT/logs/.
        """
        self.session_id = session_id

        # Default log directory: project_root/logs/
        if log_dir:
            self.log_dir = Path(log_dir)
        else:
            # Navigate up from src/ to project root, then into logs/
            self.log_dir = Path(__file__).resolve().parent.parent / "logs"

        # Create logs/ directory if it doesn't exist
        # exist_ok=True means no error if it already exists
        # parents=True means create parent directories too (like mkdir -p)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Build the log filename: session_{first8chars}_{date}.jsonl
        short_id = session_id[:8]
        date_str = datetime.now().strftime("%Y-%m-%d")
        self.log_file = self.log_dir / f"session_{short_id}_{date_str}.jsonl"

    def log_query(
        self,
        query: str,
        response: str,
        tracer: QueryTracer,
    ) -> None:
        """
        Write one query's data as a JSON line to the log file.

        Args:
            query:    The user's original question string.
            response: The agent's final response string.
            tracer:   The QueryTracer that captured pipeline events.
        """
        # Build the log entry
        entry = {
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id[:8],
            "query": query,
            "response": response[:500],  # Truncate for reasonable file sizes
            "total_time_ms": round(tracer.total_time_ms, 1),
            "total_tokens": {
                "input": tracer.total_input_tokens,
                "output": tracer.total_output_tokens,
                "total": tracer.total_input_tokens + tracer.total_output_tokens,
            },
            "llm_calls": tracer.total_llm_calls,
            "tool_calls": tracer.total_tool_calls,
            "steps": tracer.steps,
            "errors": tracer.errors,
        }

        # Append as a single JSON line
        # Using 'a' mode (append) so we don't overwrite previous queries.
        # ensure_ascii=False allows Unicode characters (medical terms, etc.)
        # default=str handles any non-serializable objects (UUIDs, paths, etc.)
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                json.dump(entry, f, ensure_ascii=False, default=str)
                f.write("\n")  # JSONL: one JSON object per line
        except Exception as e:
            # Don't crash the app if logging fails — just print a warning
            print(f"{DIM}  (Log write failed: {e}){RESET}")

    @property
    def log_file_path(self) -> str:
        """Return the full path to the current log file as a string."""
        return str(self.log_file)


# =============================================================================
# STANDALONE TEST — Run this file directly to verify it works
# =============================================================================
# This creates a fake tracer with sample data and displays it.
# Useful for testing the display formatting without running the full agent.
#
# Run: python src/query_logger.py
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Query Logger — Display Test")
    print("=" * 60)

    # Create a tracer and populate it with sample data
    tracer = QueryTracer()

    # Simulate some steps
    tracer._add_step(
        step_type="llm_call",
        name="llama-3.3-70b-versatile",
        input_text="What are the symptoms of diabetes?",
        output_text="I should search the medical knowledge base for diabetes symptoms.",
        duration_ms=142,
        metadata={
            "model": "llama-3.3-70b-versatile",
            "status": "completed",
            "input_tokens": 523,
            "output_tokens": 45,
        },
    )
    tracer.total_llm_calls = 1
    tracer.total_input_tokens = 523
    tracer.total_output_tokens = 45
    tracer.llm_call_details.append({
        "name": "LLM #1",
        "input_tokens": 523,
        "output_tokens": 45,
        "duration_ms": 142,
    })

    tracer._add_step(
        step_type="tool_call",
        name="search_medical_knowledge",
        input_text="diabetes symptoms diagnosis",
        output_text="Diabetes Mellitus is a chronic metabolic disorder...",
        duration_ms=2814,
        metadata={"status": "completed"},
    )
    tracer.total_tool_calls = 1

    tracer._add_step(
        step_type="retriever",
        name="FAISS Retrieval",
        input_text="diabetes symptoms diagnosis",
        output_text="Retrieved 4 documents",
        duration_ms=12,
        metadata={
            "status": "completed",
            "doc_count": 4,
            "documents": [
                {"index": 1, "preview": "Diabetes Mellitus — Type 2 is characterized by...", "metadata": {"category": "endocrine"}},
                {"index": 2, "preview": "Symptoms include polyuria, polydipsia, and...", "metadata": {"category": "endocrine"}},
            ],
        },
    )

    tracer._add_step(
        step_type="llm_call",
        name="llama-3.3-70b-versatile",
        input_text="Based on the search results...",
        output_text="Diabetes Mellitus is a group of metabolic diseases characterized by high blood sugar levels...",
        duration_ms=486,
        metadata={
            "model": "llama-3.3-70b-versatile",
            "status": "completed",
            "input_tokens": 324,
            "output_tokens": 198,
        },
    )
    tracer.total_llm_calls = 2
    tracer.total_input_tokens += 324
    tracer.total_output_tokens += 198
    tracer.llm_call_details.append({
        "name": "LLM #2",
        "input_tokens": 324,
        "output_tokens": 198,
        "duration_ms": 486,
    })

    tracer.query_end_time = time.perf_counter()

    # Display the full log
    display_query_log(tracer)

    # Display compact summary
    print("Compact summary (shown when debug is OFF):")
    print(format_compact_summary(tracer))

    # Test FileLogger
    print("\nTesting FileLogger...")
    logger = FileLogger(session_id="test-1234-5678-abcd")
    logger.log_query(
        query="What are the symptoms of diabetes?",
        response="Diabetes Mellitus is a group of metabolic diseases...",
        tracer=tracer,
    )
    print(f"  Log written to: {logger.log_file_path}")
    print(f"  File exists: {logger.log_file.exists()}")
    print("\n✅ Query Logger test complete!")
