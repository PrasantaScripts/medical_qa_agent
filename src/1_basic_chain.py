"""
=============================================================================
1. BASIC CHAIN — LCEL (LangChain Expression Language) Fundamentals
=============================================================================

PURPOSE:
    Learn the core building blocks of LangChain by constructing the simplest
    possible chain:  Prompt  -->  LLM  -->  Output Parser

    This is the "Hello World" of LangChain. Every RAG pipeline, agent, and
    tool-calling workflow you will build later is just a fancier version
    of this pattern.

WHAT YOU WILL LEARN:
    1. LCEL pipe (|) syntax — how LangChain chains components together
    2. The Runnable protocol — .invoke(), .stream(), .batch(), .ainvoke()
    3. ChatPromptTemplate — multiple ways to build prompts
    4. Output parsers — turning raw LLM output into usable data types
    5. Runnable utilities — RunnablePassthrough, RunnableLambda, RunnableParallel

THE BIG PICTURE (ASCII diagram):

    User Question
         |
         v
    ┌─────────────────────┐
    │  ChatPromptTemplate  │  <-- Formats the user's input into a proper prompt
    │  (system + human)    │      with system instructions and the user query
    └────────┬────────────┘
             |  (pipe operator: | )
             v
    ┌─────────────────────┐
    │     ChatGroq LLM     │  <-- Sends formatted prompt to Groq API
    │  (Llama 3.3 70B)     │      Returns an AIMessage object
    └────────┬────────────┘
             |  (pipe operator: | )
             v
    ┌─────────────────────┐
    │  StrOutputParser     │  <-- Extracts the .content string from AIMessage
    │  (string output)     │      so you get a plain str, not a LangChain object
    └────────┬────────────┘
             |
             v
        Plain String
    (ready to display)

RUN:
    python src/1_basic_chain.py

=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
# sys.path trick: We add the current file's directory to Python's module search
# path so that `from config import llm` works regardless of WHERE you run the
# script from (project root, src folder, etc.).
#
# Without this, you'd get: ModuleNotFoundError: No module named 'config'
# because Python only searches the cwd and installed packages by default.
#
# ALTERNATIVE APPROACHES (each has trade-offs):
#   1. Run with: python -m src.1_basic_chain  (treats src as a package)
#   2. Install the project: pip install -e .   (requires setup.py/pyproject.toml)
#   3. Set PYTHONPATH: export PYTHONPATH=src   (fragile, env-dependent)
#   4. Use relative import: from .config import llm (only works inside packages)
#
# The sys.path.insert approach is pragmatic for learning projects.
# =============================================================================

import sys
from pathlib import Path

# Insert the directory containing THIS file (src/) at the front of sys.path
# so Python can find config.py sitting right next to this file.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import llm  # Our ChatGroq instance from config.py


# =============================================================================
# LANGCHAIN IMPORTS — The Three Building Blocks
# =============================================================================
# Every LangChain chain needs at minimum:
#   1. A PROMPT       — to structure what we send to the LLM
#   2. An LLM         — to generate a response (already imported from config)
#   3. An OUTPUT PARSER — to convert the LLM response into a usable format
# =============================================================================

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# =============================================================================
# =============================================================================
#
#              SECTION 1:  UNDERSTANDING LCEL PIPE SYNTAX
#
# =============================================================================
# =============================================================================
#
# LCEL stands for "LangChain Expression Language."
# It lets you chain components together using the pipe operator: |
#
# WHAT THE PIPE DOES:
#   component_a | component_b | component_c
#   is equivalent to:
#   component_c.invoke(component_b.invoke(component_a.invoke(input)))
#
#   Think of it like Unix pipes:
#     cat file.txt | grep "error" | wc -l
#   Each step takes the OUTPUT of the previous step as its INPUT.
#
# WHY NOT JUST CALL FUNCTIONS MANUALLY?
#   You could do this:
#     prompt_value = prompt.invoke({"question": "..."})
#     ai_message = llm.invoke(prompt_value)
#     result = parser.invoke(ai_message)
#
#   But LCEL gives you FREE superpowers:
#     - .invoke()    — run the full chain synchronously
#     - .stream()    — get tokens one-by-one as they're generated (real-time UX)
#     - .batch()     — process multiple inputs in parallel (throughput)
#     - .ainvoke()   — async version of invoke (for web servers / FastAPI)
#     - .astream()   — async streaming
#     - .abatch()    — async batching
#
#   When you chain with |, EVERY component in the chain automatically supports
#   ALL of these methods. You write the chain ONCE and get 6 execution modes
#   for free. That's the real power of LCEL.
#
# THE RUNNABLE PROTOCOL:
#   Under the hood, every component in a chain implements the "Runnable"
#   interface. A Runnable is any object that has:
#
#     .invoke(input)        -> output           (single input, single output)
#     .stream(input)        -> Iterator[output]  (single input, streamed output)
#     .batch([input1, ...]) -> [output1, ...]    (multiple inputs, parallel)
#     .ainvoke(input)       -> output            (async single)
#     .astream(input)       -> AsyncIterator     (async stream)
#     .abatch([inputs])     -> [outputs]         (async parallel)
#
#   ChatPromptTemplate is a Runnable.  ChatGroq is a Runnable.
#   StrOutputParser is a Runnable.  When you pipe them together with |,
#   the result is ALSO a Runnable — so you can nest chains inside chains.
#
# DIAGRAM — What happens inside chain.invoke({"question": "..."}):
#
#   {"question": "What is diabetes?"}
#       |
#       |  ChatPromptTemplate.invoke()
#       |  Fills in the template variables → produces ChatPromptValue
#       v
#   ChatPromptValue([SystemMessage("You are..."), HumanMessage("What is...")])
#       |
#       |  ChatGroq.invoke()
#       |  Sends messages to Groq API → receives completion
#       v
#   AIMessage(content="Diabetes is a chronic condition...")
#       |
#       |  StrOutputParser.invoke()
#       |  Extracts .content from AIMessage → plain string
#       v
#   "Diabetes is a chronic condition..."
#
# =============================================================================


# =============================================================================
# =============================================================================
#
#              SECTION 2:  ChatPromptTemplate — BUILDING PROMPTS
#
# =============================================================================
# =============================================================================
#
# A prompt template is a reusable blueprint for LLM input. You define the
# structure once (system instructions, placeholders) and fill in variables
# at runtime.
#
# LangChain gives you SEVERAL ways to create prompts. Let's compare them:
#
# ─────────────────────────────────────────────────────────────────────────────
# METHOD 1: ChatPromptTemplate.from_messages()        *** WE USE THIS ***
# ─────────────────────────────────────────────────────────────────────────────
# Best for: Chat models (ChatGroq, ChatOpenAI, ChatAnthropic, etc.)
# Why:      Gives you full control over system/human/ai message roles.
#           Chat models are trained to respect system messages as instructions.
#
#   prompt = ChatPromptTemplate.from_messages([
#       ("system", "You are a medical assistant for VaidyaBarta."),
#       ("human", "{question}"),
#   ])
#
#   # Each tuple is (role, content).
#   # Roles: "system" — instructions the LLM always follows
#   #        "human"  — the user's message
#   #        "ai"     — previous AI response (for few-shot or multi-turn)
#   #
#   # You can also use LangChain message classes directly:
#   # from langchain_core.messages import SystemMessage, HumanMessage
#   # prompt = ChatPromptTemplate.from_messages([
#   #     SystemMessage(content="You are a medical assistant..."),
#   #     HumanMessage(content="{question}"),   # <-- still uses {variable}
#   # ])
#
# ─────────────────────────────────────────────────────────────────────────────
# METHOD 2: ChatPromptTemplate.from_template()
# ─────────────────────────────────────────────────────────────────────────────
# Best for: Quick single-message prompts (no system message).
# Downside: Creates only a HumanMessage — no system instructions.
#           For medical apps, you NEED a system prompt to control behavior.
#
#   prompt = ChatPromptTemplate.from_template(
#       "What are the symptoms of {disease}?"
#   )
#   # Equivalent to: from_messages([("human", "What are the symptoms of {disease}?")])
#   # Notice: No system message! The LLM has no medical-specific instructions.
#   #
#   # WHEN TO USE: Throwaway prompts, quick experiments, simple Q&A
#   # WHEN NOT TO USE: Production apps where you need consistent behavior
#
# ─────────────────────────────────────────────────────────────────────────────
# METHOD 3: Legacy PromptTemplate (from langchain_core.prompts)
# ─────────────────────────────────────────────────────────────────────────────
# This was the original LangChain prompt class, designed for completion-style
# models (non-chat models like text-davinci-003). Still works, but you should
# prefer ChatPromptTemplate for chat models.
#
#   from langchain_core.prompts import PromptTemplate
#
#   # Using from_template (auto-detects variables):
#   prompt = PromptTemplate.from_template(
#       "You are a medical assistant.\n\nQuestion: {question}\nAnswer:"
#   )
#
#   # Using constructor (explicit variable declaration):
#   prompt = PromptTemplate(
#       template="Question: {question}\nAnswer:",
#       input_variables=["question"],
#   )
#
#   # KEY DIFFERENCE from ChatPromptTemplate:
#   #   PromptTemplate produces a SINGLE string, not a list of messages.
#   #   Chat models work with messages (system/human/ai), not raw strings.
#   #   If you pass a PromptTemplate to a ChatModel, LangChain auto-wraps it
#   #   as a HumanMessage — but you lose the system message capability.
#   #
#   # RULE OF THUMB:
#   #   Chat model (ChatGroq, ChatOpenAI, etc.) → ChatPromptTemplate
#   #   Completion model (legacy, rare today)    → PromptTemplate
#
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# OUR PROMPT — Medical assistant for VaidyaBarta
# ─────────────────────────────────────────────────────────────────────────────
# The system message sets the LLM's persona and behavioral rules.
# The human message is a placeholder filled at runtime with the user's question.
#
# SYSTEM PROMPT DESIGN TIPS (for medical apps):
#   - Be explicit about what the model should/shouldn't do
#   - Add safety guardrails ("always recommend consulting a doctor")
#   - Specify output format expectations if needed
#   - Keep it focused — too long and the model may ignore parts
# ─────────────────────────────────────────────────────────────────────────────

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful medical assistant for the VaidyaBarta application. "
        "You provide accurate, easy-to-understand medical information to patients. "
        "Always include relevant symptoms, causes, and when to seek professional help. "
        "Be empathetic and clear. If you are unsure about something, say so honestly. "
        "Always remind users that your information is educational and they should "
        "consult a qualified healthcare professional for diagnosis and treatment."
    ),
    (
        "human",
        "{question}"
    ),
])


# =============================================================================
# =============================================================================
#
#              SECTION 3:  OUTPUT PARSERS — Converting LLM Output
#
# =============================================================================
# =============================================================================
#
# LLMs return an AIMessage object, but your application usually needs a
# specific data type: a string, a dict, a list, a Pydantic model, etc.
# Output parsers handle this conversion.
#
# ─────────────────────────────────────────────────────────────────────────────
# PARSER 1: StrOutputParser                           *** WE USE THIS ***
# ─────────────────────────────────────────────────────────────────────────────
# Simplest parser: extracts the .content string from AIMessage.
#
#   from langchain_core.output_parsers import StrOutputParser
#   parser = StrOutputParser()
#
#   # Without parser:  AIMessage(content="Diabetes is...", response_metadata={...})
#   # With parser:     "Diabetes is..."
#
#   # WHY NOT JUST DO message.content?
#   # Because StrOutputParser is a Runnable — it plugs into LCEL chains.
#   # Without it, you can't use | to pipe the LLM output to the next step.
#
# ─────────────────────────────────────────────────────────────────────────────
# PARSER 2: JsonOutputParser — when you need structured JSON
# ─────────────────────────────────────────────────────────────────────────────
# Parses the LLM's text output into a Python dict (JSON).
# You need to instruct the LLM to output JSON in the prompt.
#
#   from langchain_core.output_parsers import JsonOutputParser
#
#   json_parser = JsonOutputParser()
#
#   json_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Return your answer as JSON with keys: disease, symptoms, severity"),
#       ("human", "{question}"),
#   ])
#
#   json_chain = json_prompt | llm | json_parser
#   result = json_chain.invoke({"question": "Tell me about migraine"})
#   # result = {"disease": "Migraine", "symptoms": [...], "severity": "..."}
#   # type(result) = dict
#
#   # PRO TIP: JsonOutputParser also supports streaming! It yields partial
#   # JSON as tokens come in — useful for showing progress in UIs.
#
# ─────────────────────────────────────────────────────────────────────────────
# PARSER 3: PydanticOutputParser — type-safe structured output
# ─────────────────────────────────────────────────────────────────────────────
# The most robust parser. You define a Pydantic model (schema) and the parser:
#   1. Adds format instructions to the prompt (tells LLM the expected schema)
#   2. Parses the LLM output into a validated Pydantic object
#   3. Raises clear errors if the output doesn't match the schema
#
#   from langchain_core.output_parsers import PydanticOutputParser
#   from pydantic import BaseModel, Field
#   from typing import List
#
#   class MedicalInfo(BaseModel):
#       """Structured medical information."""
#       disease: str = Field(description="Name of the disease")
#       symptoms: List[str] = Field(description="Common symptoms")
#       severity: str = Field(description="Low, Medium, or High")
#       see_doctor: bool = Field(description="Should the patient see a doctor?")
#
#   pydantic_parser = PydanticOutputParser(pydantic_object=MedicalInfo)
#
#   # Get format instructions to include in your prompt:
#   # pydantic_parser.get_format_instructions()
#   # Returns a string like: "The output should be formatted as a JSON instance
#   # that conforms to the JSON schema below..."
#
#   pydantic_prompt = ChatPromptTemplate.from_messages([
#       ("system", "You are a medical assistant. {format_instructions}"),
#       ("human", "{question}"),
#   ])
#
#   # Use .partial() to fill in the format instructions at definition time
#   pydantic_prompt = pydantic_prompt.partial(
#       format_instructions=pydantic_parser.get_format_instructions()
#   )
#
#   pydantic_chain = pydantic_prompt | llm | pydantic_parser
#   result = pydantic_chain.invoke({"question": "Tell me about asthma"})
#   # result.disease   -> "Asthma"
#   # result.symptoms  -> ["Wheezing", "Shortness of breath", ...]
#   # result.severity  -> "Medium"
#   # result.see_doctor -> True
#   # type(result) = MedicalInfo  (fully validated Pydantic object!)
#
#   # WHY USE THIS?  In VaidyaBarta, you might want to store structured
#   # medical data in a database, or render it in a specific UI layout.
#   # Pydantic ensures the LLM's output matches your app's expectations.
#
# ─────────────────────────────────────────────────────────────────────────────
# PARSER 4: CommaSeparatedListOutputParser — quick list extraction
# ─────────────────────────────────────────────────────────────────────────────
# When you just need a simple list (not JSON, not a full Pydantic model).
#
#   from langchain_core.output_parsers import CommaSeparatedListOutputParser
#
#   list_parser = CommaSeparatedListOutputParser()
#
#   list_prompt = ChatPromptTemplate.from_messages([
#       ("system", "List items separated by commas. {format_instructions}"),
#       ("human", "List 5 symptoms of {disease}"),
#   ])
#   list_prompt = list_prompt.partial(
#       format_instructions=list_parser.get_format_instructions()
#   )
#
#   list_chain = list_prompt | llm | list_parser
#   result = list_chain.invoke({"disease": "flu"})
#   # result = ["Fever", "Body aches", "Fatigue", "Cough", "Headache"]
#   # type(result) = list
#
# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY — Which parser to use:
# ─────────────────────────────────────────────────────────────────────────────
#
#   ┌──────────────────────────────┬─────────────┬──────────────────────────┐
#   │ Parser                       │ Output Type │ Best For                 │
#   ├──────────────────────────────┼─────────────┼──────────────────────────┤
#   │ StrOutputParser              │ str         │ Display text, chatbots   │
#   │ JsonOutputParser             │ dict        │ APIs, flexible JSON      │
#   │ PydanticOutputParser         │ BaseModel   │ Type-safe structured data│
#   │ CommaSeparatedListOutputParser│ list[str]  │ Simple lists             │
#   └──────────────────────────────┴─────────────┴──────────────────────────┘
#
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# OUR OUTPUT PARSER — StrOutputParser (simplest, perfect for a chatbot)
# ─────────────────────────────────────────────────────────────────────────────
# For this first chain, we just want the LLM's response as a plain string.
# In later files, we'll use PydanticOutputParser for structured medical data.
# ─────────────────────────────────────────────────────────────────────────────

output_parser = StrOutputParser()


# =============================================================================
# =============================================================================
#
#              SECTION 4:  BUILDING THE CHAIN WITH LCEL
#
# =============================================================================
# =============================================================================
#
# This is where the magic happens. We combine our three components into
# a single chain using the | (pipe) operator.
#
# READING THE CHAIN LEFT TO RIGHT:
#   prompt  |  llm  |  output_parser
#     ^         ^         ^
#     |         |         |
#   Takes a    Takes     Takes AIMessage,
#   dict,      messages, returns a string
#   returns    returns
#   messages   AIMessage
#
# THE PIPE OPERATOR creates a RunnableSequence under the hood:
#   chain = RunnableSequence(first=prompt, middle=[llm], last=output_parser)
#
# You can inspect the chain:
#   print(chain)              # Shows the sequence of components
#   print(chain.input_schema) # Shows expected input (dict with "question")
#   print(chain.output_schema)# Shows expected output (str)
#
# =============================================================================

chain = prompt | llm | output_parser

# That's it! One line. This chain:
#   1. Takes {"question": "..."} as input
#   2. Formats it into [SystemMessage, HumanMessage]
#   3. Sends those messages to Groq's Llama 3.3 70B
#   4. Returns the response as a plain string


# =============================================================================
# =============================================================================
#
#              SECTION 5:  RUNNABLE UTILITIES
#              (RunnablePassthrough, RunnableLambda, RunnableParallel)
#
# =============================================================================
# =============================================================================
#
# These are helper Runnables that let you build more complex chains.
# We don't use them in THIS basic chain, but you'll need them constantly
# in RAG pipelines (file 4+), so let's learn them now.
#
# ─────────────────────────────────────────────────────────────────────────────
# UTILITY 1: RunnablePassthrough — pass input through unchanged
# ─────────────────────────────────────────────────────────────────────────────
# "Do nothing" runnable. Sounds useless? It's actually essential for RAG.
#
#   from langchain_core.runnables import RunnablePassthrough
#
#   # Example: You have a retriever that fetches documents, but you also
#   # need to pass the original question to the prompt.
#   # RunnablePassthrough lets you keep the original input alongside
#   # transformed versions.
#
#   # RAG chain pattern (preview of what we'll build in file 4):
#   #
#   #   rag_chain = (
#   #       {
#   #           "context": retriever | format_docs,  # fetch & format documents
#   #           "question": RunnablePassthrough(),    # pass question through as-is
#   #       }
#   #       | prompt
#   #       | llm
#   #       | output_parser
#   #   )
#   #   rag_chain.invoke("What is diabetes?")
#   #   # The dict step produces:
#   #   # {
#   #   #   "context": "Doc1: Diabetes is... Doc2: Symptoms include...",
#   #   #   "question": "What is diabetes?"  <-- passed through unchanged
#   #   # }
#   #   # Then prompt fills in {context} and {question} from this dict.
#
#   # RunnablePassthrough.assign() — even more powerful:
#   # Keeps ALL existing keys AND adds new computed ones.
#   #
#   #   chain = RunnablePassthrough.assign(
#   #       word_count=lambda x: len(x["question"].split())
#   #   )
#   #   chain.invoke({"question": "What is diabetes?"})
#   #   # Returns: {"question": "What is diabetes?", "word_count": 3}
#   #   # Original "question" is kept, "word_count" is added.
#
# ─────────────────────────────────────────────────────────────────────────────
# UTILITY 2: RunnableLambda — wrap any function as a Runnable
# ─────────────────────────────────────────────────────────────────────────────
# Turns a plain Python function into a Runnable so it can be used with |
#
#   from langchain_core.runnables import RunnableLambda
#
#   # Example: Add a post-processing step to your chain
#   def add_disclaimer(text: str) -> str:
#       return text + "\n\n⚕️ Disclaimer: Consult a doctor for medical advice."
#
#   chain_with_disclaimer = prompt | llm | output_parser | RunnableLambda(add_disclaimer)
#   # Now every response automatically gets a disclaimer appended!
#
#   # Example: Preprocessing input before it reaches the prompt
#   def clean_input(data: dict) -> dict:
#       """Normalize the question text."""
#       data["question"] = data["question"].strip().lower()
#       return data
#
#   chain_with_cleaning = RunnableLambda(clean_input) | prompt | llm | output_parser
#
#   # Example: Logging/debugging mid-chain
#   def debug_log(data):
#       print(f"[DEBUG] Data at this point: {type(data)} = {str(data)[:200]}")
#       return data  # IMPORTANT: always return the data so the chain continues
#
#   debug_chain = prompt | RunnableLambda(debug_log) | llm | output_parser
#   # Prints the ChatPromptValue between prompt and LLM — great for debugging!
#
#   # SHORTCUT: You can also use the @chain decorator instead of RunnableLambda:
#   # from langchain_core.runnables import chain as chain_decorator
#   #
#   # @chain_decorator
#   # def my_custom_step(input_data):
#   #     # your logic here
#   #     return transformed_data
#   #
#   # full_chain = prompt | my_custom_step | llm | output_parser
#
# ─────────────────────────────────────────────────────────────────────────────
# UTILITY 3: RunnableParallel — run multiple chains simultaneously
# ─────────────────────────────────────────────────────────────────────────────
# Runs multiple Runnables in parallel and collects their outputs into a dict.
#
#   from langchain_core.runnables import RunnableParallel
#
#   # Example: Get both a short answer and a detailed explanation at once
#   short_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Give a one-sentence answer."),
#       ("human", "{question}"),
#   ])
#   detailed_prompt = ChatPromptTemplate.from_messages([
#       ("system", "Give a detailed medical explanation with causes and symptoms."),
#       ("human", "{question}"),
#   ])
#
#   parallel_chain = RunnableParallel(
#       short_answer=short_prompt | llm | output_parser,
#       detailed_answer=detailed_prompt | llm | output_parser,
#   )
#
#   result = parallel_chain.invoke({"question": "What is hypertension?"})
#   # result = {
#   #     "short_answer": "Hypertension is high blood pressure...",
#   #     "detailed_answer": "Hypertension, commonly known as high blood pressure..."
#   # }
#   # Both chains ran IN PARALLEL — roughly 2x faster than running sequentially!
#
#   # DICT SHORTHAND — a plain dict in a chain is auto-converted to RunnableParallel:
#   #   These are EQUIVALENT:
#   #   RunnableParallel(context=retriever, question=RunnablePassthrough())
#   #   {"context": retriever, "question": RunnablePassthrough()}
#   #
#   #   You'll see the dict shorthand everywhere in RAG chains.
#
# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY — When to use each utility:
# ─────────────────────────────────────────────────────────────────────────────
#
#   ┌──────────────────────┬────────────────────────────────────────────────┐
#   │ Utility              │ Use When...                                    │
#   ├──────────────────────┼────────────────────────────────────────────────┤
#   │ RunnablePassthrough  │ You need to forward input unchanged (RAG)     │
#   │ RunnablePassthrough  │                                                │
#   │   .assign()          │ You want to ADD computed keys to existing data│
#   │ RunnableLambda       │ You need custom Python logic in a chain       │
#   │ RunnableParallel     │ You want to run multiple things at once       │
#   └──────────────────────┴────────────────────────────────────────────────┘
#
# =============================================================================


# =============================================================================
# =============================================================================
#
#              SECTION 6:  RUNNING THE CHAIN — .invoke(), .stream(), .batch()
#
# =============================================================================
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  LCEL Basic Chain Demo — VaidyaBarta Medical Assistant")
    print("=" * 70)

    # =========================================================================
    # DEMO 1: .invoke() — Synchronous, single question
    # =========================================================================
    # .invoke() sends one input through the chain and waits for the complete
    # response. This is the simplest way to use a chain.
    #
    # INPUT:  a dict matching the prompt's template variables
    #         Our prompt has {question}, so we pass {"question": "..."}
    # OUTPUT: a string (because StrOutputParser is the last step)
    #
    # WHEN TO USE:
    #   - Backend APIs where you need the full answer before responding
    #   - Scripts and batch processing
    #   - Testing and development
    #
    # WHEN NOT TO USE:
    #   - User-facing chat interfaces (use .stream() instead — feels faster)
    # =========================================================================

    print("\n" + "-" * 70)
    print("  DEMO 1: .invoke() — Single question, full response")
    print("-" * 70)

    question = "What are the symptoms of diabetes?"
    print(f"\n  Question: {question}\n")

    response = chain.invoke({"question": question})

    print(f"  Answer:\n{response}")

    # =========================================================================
    # DEMO 2: .stream() — Real-time token-by-token output
    # =========================================================================
    # .stream() returns an iterator that yields output CHUNKS as the LLM
    # generates them. For StrOutputParser, each chunk is a small piece of text
    # (usually a few tokens — sometimes a word, sometimes a partial word).
    #
    # WHY STREAM?
    #   Without streaming: User sees nothing for 2-5 seconds, then BOOM full answer.
    #   With streaming:    User sees tokens appearing immediately, word by word.
    #
    #   This is CRITICAL for UX in medical apps. When someone asks about symptoms,
    #   waiting 5 seconds feels like the app is broken. Streaming makes it feel
    #   responsive and alive.
    #
    # HOW IT WORKS INTERNALLY:
    #   1. Prompt formats the messages (instant)
    #   2. LLM starts generating tokens and yields them one-by-one via SSE
    #      (Server-Sent Events from the Groq API)
    #   3. StrOutputParser extracts .content from each partial AIMessage
    #   4. You receive each token/chunk as a string
    #
    # DIAGRAM:
    #   LLM generates:  "Diabetes" " is" " a" " chronic" " condition" "..."
    #                      ^         ^     ^      ^          ^
    #                      |         |     |      |          |
    #   Your code gets:  chunk1   chunk2 chunk3 chunk4    chunk5  ...
    #   (each yielded by the iterator as soon as it's available)
    #
    # NOTE: The exact chunking depends on the model and API. You might get
    #   one token per chunk, or several tokens grouped together.
    # =========================================================================

    print("\n" + "-" * 70)
    print("  DEMO 2: .stream() — Watch tokens appear in real-time")
    print("-" * 70)

    question = "What are the common causes of headaches?"
    print(f"\n  Question: {question}\n")
    print("  Answer (streaming):\n")

    # Iterate over the stream — each chunk is a piece of the response
    for chunk in chain.stream({"question": question}):
        # print with end="" to avoid newlines between chunks
        # flush=True forces Python to print immediately (no buffering)
        print(chunk, end="", flush=True)

    print()  # Final newline after streaming completes

    # =========================================================================
    # DEMO 3: .batch() — Process multiple questions in parallel
    # =========================================================================
    # .batch() takes a LIST of inputs and processes them all, potentially
    # in parallel (depending on the LLM provider's concurrency support).
    #
    # WHY BATCH?
    #   If you have 10 questions, sequential .invoke() takes ~10x the time
    #   of a single call. .batch() can overlap the API calls, cutting the
    #   total time significantly.
    #
    # INPUT:  a list of dicts, each matching the prompt's template variables
    #         [{"question": "Q1"}, {"question": "Q2"}, ...]
    # OUTPUT: a list of strings (one per input, in the same order)
    #
    # OPTIONAL PARAMETERS:
    #   .batch(inputs, config={"max_concurrency": 5})
    #   max_concurrency controls how many inputs are processed simultaneously.
    #   Default varies by provider. For Groq free tier (30 req/min), keep it low.
    #
    # WHEN TO USE:
    #   - Processing a dataset of questions
    #   - Generating summaries for multiple documents
    #   - Running evaluations or benchmarks
    #   - Pre-generating FAQ answers for VaidyaBarta
    # =========================================================================

    print("\n" + "-" * 70)
    print("  DEMO 3: .batch() — Multiple questions in parallel")
    print("-" * 70)

    questions = [
        {"question": "What is hypertension and how is it managed?"},
        {"question": "What are the early warning signs of a stroke?"},
    ]

    print(f"\n  Sending {len(questions)} questions in parallel...\n")

    # batch() returns a list of responses, one per input question
    responses = chain.batch(questions)

    for i, (q, r) in enumerate(zip(questions, responses), 1):
        print(f"  --- Question {i}: {q['question']}")
        print(f"  Answer:\n{r}")
        print()

    # =========================================================================
    # WHAT'S NEXT?
    # =========================================================================
    # You now understand the fundamental LCEL chain:
    #   Prompt | LLM | OutputParser
    #
    # Next files will build on this:
    #   2_structured_output.py  — PydanticOutputParser for structured medical data
    #   3_document_loader.py    — Loading medical documents (PDF, web, etc.)
    #   4_retrieval_chain.py    — RAG: Retriever + this chain = smart answers
    #   5_agent.py              — Tool-calling agent for VaidyaBarta
    # =========================================================================

    print("=" * 70)
    print("  Done! You've learned the basics of LCEL chains.")
    print("  Next: Run src/2_structured_output.py for structured output parsing.")
    print("=" * 70)
