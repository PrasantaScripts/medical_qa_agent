"""
=============================================================================
TEXT SPLITTER — Chunking Documents for RAG Retrieval
=============================================================================

PURPOSE:
    Take the large medical documents from medical_knowledge_base.json and SPLIT
    them into smaller, focused chunks that fit inside an LLM's context window
    and can be retrieved with precision.

    This is Step 3 in the RAG pipeline:
        prepare_data.py → 2_document_loader.py → [3_text_splitter.py] → 4_embeddings.py → ...

WHY CHUNKING MATTERS:
    Imagine you have a 2000-word document about "Diabetes Mellitus Type 2" that
    covers symptoms, diagnosis, treatment, diet, complications, and monitoring.
    If a user asks "What tests diagnose diabetes?", you don't want to shove
    all 2000 words into the LLM prompt — that wastes tokens and dilutes the
    answer. You want JUST the diagnosis/testing paragraph.

    Three core reasons chunking is essential:

    1. TOKEN LIMITS:
       Every LLM has a maximum context window (e.g., Llama 3.3 = 128K tokens).
       If your knowledge base has 500 documents × 1000 tokens each = 500K tokens,
       you physically cannot fit them all. You must retrieve only the RELEVANT
       chunks. Smaller chunks = more precise retrieval = fewer tokens wasted.

    2. RETRIEVAL PRECISION:
       Embeddings capture the "average meaning" of a chunk. A 2000-word document
       about diabetes has an embedding that is a BLEND of all subtopics.
       When you search for "diabetes blood tests", the embedding of the full doc
       might match — but so might a doc about "general blood testing". However,
       a 200-word chunk SPECIFICALLY about "HbA1c and fasting glucose tests for
       diagnosing diabetes" will have a much sharper, more precise embedding.
       Smaller chunks → sharper embeddings → better search results.

    3. CONTEXT WINDOW EFFICIENCY:
       Even if your LLM has 128K tokens, stuffing it with 50K tokens of context
       leads to the "lost in the middle" problem — LLMs pay less attention to
       information in the middle of long prompts. Compact, relevant chunks
       (say 5 × 500 tokens = 2500 tokens) give the LLM focused context.

CHUNKING IS A TRADE-OFF:
    ┌─────────────────────────────┬──────────────────────────────────────────┐
    │ Too Small (e.g., 100 chars) │ Loses context. "insulin resistance" with │
    │                             │ no surrounding explanation is useless.   │
    ├─────────────────────────────┼──────────────────────────────────────────┤
    │ Too Large (e.g., 5000 chars)│ Embedding becomes diluted "average" of  │
    │                             │ many topics. Retrieval is less precise.  │
    ├─────────────────────────────┼──────────────────────────────────────────┤
    │ Sweet Spot (300-800 chars)  │ Each chunk covers ONE focused idea with │
    │                             │ enough context to be self-contained.     │
    └─────────────────────────────┴──────────────────────────────────────────┘

CHUNK_SIZE vs CHUNK_OVERLAP:
    chunk_size = Maximum number of characters (or tokens) per chunk.
    chunk_overlap = How many characters from the END of one chunk appear at
                    the START of the next chunk.

    Example with chunk_size=10, chunk_overlap=3:
        Original:  "ABCDEFGHIJKLMNOP"
        Chunk 1:   "ABCDEFGHIJ"      (10 chars)
        Chunk 2:      "HIJKLMNOP"    (starts 3 chars back from where chunk 1 ended)

    WHY OVERLAP?
        Without overlap, a sentence that straddles a chunk boundary gets torn
        in half — neither chunk has the complete thought. Overlap creates a
        "safety net" so boundary sentences appear in at least one chunk fully.

        For our medical data:
        - chunk_size=500: Roughly 1-2 paragraphs, enough for one medical concept
        - chunk_overlap=50: ~1 sentence of overlap, catches boundary sentences

RUN:
    python src/3_text_splitter.py

=============================================================================
"""

import sys
import json
from pathlib import Path

# =============================================================================
# PATH SETUP — Allow importing from sibling files
# =============================================================================
# Python only searches the current directory and installed packages by default.
# sys.path.insert(0, ...) tells Python: "Also look in THIS directory for imports."
# We point it at the src/ folder so we can import config.py directly.
#
# WHY sys.path.insert(0, ...) instead of relative imports?
#   - Relative imports (from .config import ...) only work inside packages
#   - When you run "python src/3_text_splitter.py" directly, Python treats it
#     as a standalone script, not part of a package
#   - sys.path.insert lets us import as if everything is in the same directory
#
# ALTERNATIVE: You could use "python -m src.3_text_splitter" from project root,
# but that requires __init__.py and is less intuitive for learning.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PATHS


# =============================================================================
# IMPORT: RecursiveCharacterTextSplitter (our chosen splitter)
# =============================================================================
# LangChain provides many text splitters in langchain_text_splitters.
# We import the one we'll actually use here. The others are explained in
# comments below with full code examples so you can learn all the options.
# =============================================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter


# =============================================================================
# DOCUMENT LOADING — Replicate logic from 2_document_loader.py
# =============================================================================
# We re-implement the loading here so this file is self-contained and runnable
# on its own. In a production pipeline, you'd import from the loader module.
#
# The knowledge base JSON has this structure:
# [
#     {
#         "page_content": "Diabetes Mellitus Type 2: A chronic metabolic...",
#         "metadata": {"source": "...", "category": "diagnosis", ...}
#     },
#     ...
# ]
#
# We convert each dict into a LangChain Document object, which is the standard
# format that all LangChain splitters, embeddings, and vector stores expect.
# =============================================================================

from langchain_core.documents import Document


def load_documents_from_knowledge_base():
    """
    Load the medical knowledge base JSON and convert to LangChain Documents.

    Returns:
        list[Document]: List of Document objects with page_content and metadata.

    Raises:
        FileNotFoundError: If medical_knowledge_base.json doesn't exist.
            Run 'python scripts/prepare_data.py' first to generate it.
    """
    kb_path = PATHS["knowledge_base"]

    if not kb_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {kb_path}\n"
            f"Run 'python scripts/prepare_data.py' first to generate it."
        )

    with open(kb_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # -------------------------------------------------------------------------
    # Convert each raw dict → LangChain Document
    # Document(page_content="...", metadata={...}) is LangChain's universal format.
    # Every component in LangChain (splitters, embeddings, retrievers, chains)
    # works with Document objects. Think of it as the "lingua franca" of LangChain.
    # -------------------------------------------------------------------------
    documents = []
    for item in raw_data:
        doc = Document(
            page_content=item["page_content"],
            metadata=item.get("metadata", {}),
        )
        documents.append(doc)

    return documents


# =============================================================================
# =============================== TECHNIQUE 1 ================================
# RecursiveCharacterTextSplitter (CHOSEN FOR THIS PROJECT)
# =============================================================================
#
# This is the MOST COMMONLY USED splitter and the one recommended by LangChain
# for general-purpose text. It tries to keep semantically related text together
# by splitting along a HIERARCHY of separators.
#
# HOW IT WORKS — The Separator Hierarchy:
#   The splitter tries each separator in order, from "most meaningful" to "least":
#
#   separators = ["\n\n", "\n", " ", ""]
#                   ↑       ↑     ↑    ↑
#                   │       │     │    └─ Last resort: split mid-word (character by character)
#                   │       │     └────── Split on spaces (between words)
#                   │       └──────────── Split on newlines (between lines)
#                   └──────────────────── Split on double newlines (between paragraphs)
#
#   Algorithm:
#   1. First, try to split on "\n\n" (paragraph breaks)
#   2. If a resulting piece is STILL larger than chunk_size, try "\n" (line breaks)
#   3. If still too large, try " " (word boundaries)
#   4. If a single word is larger than chunk_size, split character by character
#
#   This "recursive" approach means paragraphs stay intact when possible,
#   then sentences, then words — always preferring the most natural break point.
#
# WHY THIS IS BEST FOR MEDICAL TEXT:
#   Medical documents are organized in paragraphs (symptoms, diagnosis, treatment).
#   RecursiveCharacterTextSplitter keeps each paragraph together when it fits,
#   which preserves the logical grouping of medical information.
#
# CODE (what we actually use below):
#   text_splitter = RecursiveCharacterTextSplitter(
#       chunk_size=500,          # Max 500 characters per chunk
#       chunk_overlap=50,        # 50 chars shared between consecutive chunks
#       length_function=len,     # Use Python's len() to measure chunk size
#       is_separator_regex=False # Treat separators as literal strings, not regex
#   )
#   chunks = text_splitter.split_documents(documents)
#
# =============================================================================


# =============================================================================
# =============================== TECHNIQUE 2 ================================
# CharacterTextSplitter — Simple single-separator splitting
# =============================================================================
#
# The simplest splitter. Uses ONE separator to split text, then merges pieces
# back together up to chunk_size. No hierarchy, no recursion.
#
# WHEN TO USE:
#   - Text with a very clear, consistent delimiter (e.g., always "\n\n" between sections)
#   - Log files separated by newlines
#   - CSV-like data where each line is independent
#
# WHEN NOT TO USE:
#   - Prose/narrative text where paragraph sizes vary wildly
#   - If paragraphs can be larger than chunk_size (it won't sub-split them
#     intelligently — it just warns and returns oversized chunks)
#
# CODE EXAMPLE:
#   from langchain_text_splitters import CharacterTextSplitter
#
#   splitter = CharacterTextSplitter(
#       separator="\n\n",      # Split ONLY on double newlines
#       chunk_size=500,
#       chunk_overlap=50,
#       length_function=len,
#   )
#   chunks = splitter.split_documents(documents)
#
# COMPARISON WITH RecursiveCharacterTextSplitter:
#   Character:   Splits on "\n\n" only. If a paragraph is 800 chars, it stays
#                as one oversized chunk (with a warning).
#   Recursive:   Splits on "\n\n" first, then if 800 chars, tries "\n",
#                then " ", to get it under chunk_size. Much smarter.
#
# =============================================================================


# =============================================================================
# =============================== TECHNIQUE 3 ================================
# TokenTextSplitter — Token-level precision for LLM context windows
# =============================================================================
#
# Instead of counting CHARACTERS, this counts TOKENS (the units LLMs actually
# process). This gives you precise control over how much of the LLM's context
# window each chunk will consume.
#
# WHY TOKENS MATTER:
#   "Diabetes mellitus" = 2 words, 19 characters, but might be 3-4 tokens.
#   LLM limits are in TOKENS, not characters. A chunk of 500 characters might
#   be 100-150 tokens depending on the text. TokenTextSplitter lets you say
#   "each chunk should be exactly 128 tokens" for precise budget control.
#
# WHEN TO USE:
#   - When you need to precisely control token count per chunk
#   - When building prompts where every token matters (expensive API calls)
#   - When chunks will be fed to models with small context windows
#
# CODE EXAMPLE:
#   from langchain_text_splitters import TokenTextSplitter
#
#   splitter = TokenTextSplitter(
#       chunk_size=128,        # 128 TOKENS (not characters!)
#       chunk_overlap=20,      # 20 tokens overlap
#       # encoding_name="cl100k_base",  # OpenAI's tokenizer (default)
#       # Alternatively, use model_name to auto-detect:
#       # model_name="gpt-4",  # Uses the tokenizer for this model
#   )
#   chunks = splitter.split_documents(documents)
#
# NOTE: Requires the 'tiktoken' package: pip install tiktoken
# The default tokenizer (cl100k_base) is OpenAI's. For Llama models, token
# counts may differ slightly, but it's close enough for chunking purposes.
#
# =============================================================================


# =============================================================================
# =============================== TECHNIQUE 4 ================================
# SemanticChunker — AI-powered, embedding-based splitting
# =============================================================================
#
# The most intelligent splitter. Instead of using fixed character/token counts,
# it uses EMBEDDINGS to detect where the MEANING of the text shifts, and splits
# at those semantic boundaries.
#
# HOW IT WORKS:
#   1. Splits text into sentences
#   2. Generates an embedding for each sentence
#   3. Compares consecutive sentence embeddings (cosine similarity)
#   4. Where similarity DROPS significantly = topic boundary = split point
#
#   Example: In a diabetes document, sentences about "symptoms" are similar to
#   each other but DIFFERENT from sentences about "treatment". The similarity
#   drop between the last symptom sentence and the first treatment sentence
#   signals a natural split point.
#
# WHEN TO USE:
#   - Long, varied documents where topics shift unpredictably
#   - When you want the HIGHEST QUALITY chunks (at the cost of speed)
#   - Research papers, textbooks, articles with multiple sections
#
# WHEN NOT TO USE:
#   - Short documents (nothing to split semantically)
#   - Very uniform text (no topic shifts to detect)
#   - Speed-critical pipelines (embedding every sentence is slow)
#
# CODE EXAMPLE:
#   from langchain_experimental.text_splitter import SemanticChunker
#   from langchain_huggingface import HuggingFaceEmbeddings
#
#   embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#
#   splitter = SemanticChunker(
#       embeddings=embeddings,
#       breakpoint_threshold_type="percentile",  # How to detect topic shifts
#       # Options for breakpoint_threshold_type:
#       #   "percentile" — split where distance > Nth percentile (default)
#       #   "standard_deviation" — split where distance > mean + N*std
#       #   "interquartile" — split where distance > Q3 + 1.5*IQR
#       breakpoint_threshold_amount=95,  # 95th percentile = only split at big shifts
#   )
#   chunks = splitter.split_documents(documents)
#
# REQUIRES: pip install langchain-experimental
# (Listed in requirements.txt as optional — uncomment to use)
#
# =============================================================================


# =============================================================================
# =============================== TECHNIQUE 5 ================================
# MarkdownTextSplitter / HTMLTextSplitter — Structure-aware splitting
# =============================================================================
#
# These splitters understand document STRUCTURE. Instead of blindly counting
# characters, they split along structural elements like headers, code blocks,
# and HTML tags.
#
# MARKDOWNTEXTSPLITTER:
#   Splits on Markdown structural elements in this hierarchy:
#   ["\n#{1,6} ", "```\n", "\n\\*\\*\\*+\n", "\n---+\n", "\n___+\n",
#    "\n\n", "\n", " ", ""]
#
#   Translation:
#     1. Headers (# H1, ## H2, etc.)     — biggest structural break
#     2. Code blocks (```)                — keep code together
#     3. Horizontal rules (*** / --- / ___) — section dividers
#     4. Paragraphs (\n\n)               — normal text breaks
#     5. Lines, words, characters         — fallback (same as Recursive)
#
# CODE EXAMPLE (Markdown):
#   from langchain_text_splitters import MarkdownTextSplitter
#
#   splitter = MarkdownTextSplitter(
#       chunk_size=500,
#       chunk_overlap=50,
#   )
#   chunks = splitter.split_documents(markdown_documents)
#
# HTMLTEXTSPLITTER:
#   Similar concept but for HTML. Splits along HTML tags:
#   ["<div>", "<p>", "<br>", "<li>", "<h1>", "<h2>", ... , "\n\n", "\n", " ", ""]
#
# CODE EXAMPLE (HTML):
#   from langchain_text_splitters import HTMLHeaderTextSplitter
#
#   # This one is extra smart — it extracts headers as METADATA
#   splitter = HTMLHeaderTextSplitter(
#       headers_to_split_on=[
#           ("h1", "Header 1"),
#           ("h2", "Header 2"),
#           ("h3", "Header 3"),
#       ]
#   )
#   # Result: each chunk has metadata like {"Header 1": "Diabetes", "Header 2": "Symptoms"}
#   chunks = splitter.split_text(html_string)
#
# WHEN TO USE:
#   - Loading Markdown docs (README files, documentation, wiki pages)
#   - Loading HTML pages (web scraping, saved articles)
#   - Any document with explicit structural markup
#
# =============================================================================


# =============================================================================
# =============================== TECHNIQUE 6 ================================
# RecursiveJsonSplitter — Splitting structured JSON data
# =============================================================================
#
# Designed specifically for JSON data. Instead of treating JSON as flat text,
# it understands the nested structure and splits along JSON boundaries (objects
# and arrays) while keeping the JSON VALID in each chunk.
#
# HOW IT WORKS:
#   1. Traverses the JSON tree (nested dicts and lists)
#   2. Measures the size of each subtree
#   3. Splits large subtrees into smaller valid JSON chunks
#   4. Each chunk is still valid JSON (not a broken string fragment)
#
# WHY THIS MATTERS:
#   If you split JSON as plain text, you get broken JSON:
#     {"name": "Aspirin", "dosage": "500mg", "side_effe    ← BROKEN!
#   RecursiveJsonSplitter never breaks mid-key or mid-value.
#
# CODE EXAMPLE:
#   from langchain_text_splitters import RecursiveJsonSplitter
#
#   splitter = RecursiveJsonSplitter(
#       max_chunk_size=500,  # Max characters per JSON chunk
#   )
#
#   # From a Python dict:
#   json_data = {"patients": [{"name": "John", ...}, {"name": "Jane", ...}]}
#   chunks = splitter.split_json(json_data=json_data)
#   # Returns: list of smaller dicts, each valid JSON
#
#   # Or convert to Documents directly:
#   docs = splitter.create_documents(
#       texts=[json_data],   # Note: pass the actual dict, not a string
#   )
#
# WHEN TO USE:
#   - API responses (most APIs return JSON)
#   - Database exports
#   - Configuration files
#   - Any structured data you want to make searchable
#
# WHY WE DON'T USE IT HERE:
#   Our medical_knowledge_base.json was already designed with RAG in mind —
#   each object's page_content is a readable text paragraph, not nested JSON.
#   We load it into Documents first, then split the TEXT. But if you had raw
#   FHIR medical records (deeply nested JSON), RecursiveJsonSplitter would
#   be the right choice.
#
# =============================================================================


# =============================================================================
# SUMMARY: CHOOSING THE RIGHT SPLITTER
# =============================================================================
#
# ┌────────────────────────────────────┬──────────────────────────────────────────┐
# │ Splitter                           │ Best For                                 │
# ├────────────────────────────────────┼──────────────────────────────────────────┤
# │ RecursiveCharacterTextSplitter     │ General text, articles, medical docs  ← │
# │ CharacterTextSplitter              │ Simple text with uniform delimiters      │
# │ TokenTextSplitter                  │ Precise token budgeting for LLM calls    │
# │ SemanticChunker                    │ Highest quality, topic-aware splitting   │
# │ MarkdownTextSplitter               │ Markdown documents (.md files)           │
# │ HTMLHeaderTextSplitter             │ Web pages, HTML content                  │
# │ RecursiveJsonSplitter              │ JSON data, API responses                 │
# └────────────────────────────────────┴──────────────────────────────────────────┘
#
# FOR THIS PROJECT: RecursiveCharacterTextSplitter with chunk_size=500
# Because our medical documents are plain text paragraphs with natural
# paragraph breaks. 500 chars ≈ 3-5 sentences ≈ one focused medical concept.
#
# =============================================================================


# =============================================================================
# CREATE THE TEXT SPLITTER
# =============================================================================
# This is the splitter instance we use throughout the project.
# Other files can import it: from 3_text_splitter import text_splitter, split_documents
# =============================================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,          # Max 500 characters per chunk
    chunk_overlap=50,        # 50 chars overlap between consecutive chunks
    length_function=len,     # Measure size by character count (default)
    is_separator_regex=False,  # Separators are literal strings, not regex patterns
    # -------------------------------------------------------------------------
    # separators: The hierarchy of split points (default shown below).
    # You can customize this! For example, if your medical docs use "---" as
    # section dividers, you could add it:
    #   separators=["\n\n", "\n---\n", "\n", " ", ""]
    # -------------------------------------------------------------------------
    separators=["\n\n", "\n", " ", ""],  # Default — shown explicitly for clarity
)


def split_documents(documents):
    """
    Split a list of Documents into smaller chunks using RecursiveCharacterTextSplitter.

    Each chunk inherits the metadata from its parent document, so you can always
    trace a chunk back to its source (e.g., which category, which doc_type).

    Args:
        documents (list[Document]): Documents loaded from the knowledge base.

    Returns:
        list[Document]: Smaller Document chunks, each with inherited metadata.

    Example:
        >>> docs = load_documents_from_knowledge_base()
        >>> chunks = split_documents(docs)
        >>> print(f"Split {len(docs)} docs into {len(chunks)} chunks")
    """
    # -------------------------------------------------------------------------
    # split_documents() does three things:
    #   1. Takes each Document's page_content
    #   2. Splits it using the separator hierarchy
    #   3. Returns new Document objects — each chunk gets the SAME metadata
    #      as the original document (source, category, etc.)
    #
    # This metadata inheritance is crucial for RAG! When you retrieve a chunk,
    # you need to know: "This chunk came from a 'diagnosis' document about
    # 'endocrine' conditions." That metadata helps with filtering and display.
    # -------------------------------------------------------------------------
    chunks = text_splitter.split_documents(documents)
    return chunks


# =============================================================================
# MAIN — Demo: Load, Split, Compare, and Inspect
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  TEXT SPLITTER — Chunking Medical Documents for RAG")
    print("=" * 70)

    # =========================================================================
    # STEP 1: Load documents from the knowledge base
    # =========================================================================
    print("\n--- Step 1: Loading documents ---")
    try:
        documents = load_documents_from_knowledge_base()
        print(f"   Loaded {len(documents)} documents from knowledge base")
    except FileNotFoundError as e:
        print(f"   ERROR: {e}")
        print("   Please run 'python scripts/prepare_data.py' first.")
        sys.exit(1)

    # Show a quick summary of what we loaded
    if documents:
        total_chars = sum(len(doc.page_content) for doc in documents)
        avg_chars = total_chars // len(documents)
        max_chars = max(len(doc.page_content) for doc in documents)
        min_chars = min(len(doc.page_content) for doc in documents)
        print(f"   Total characters: {total_chars:,}")
        print(f"   Average doc size: {avg_chars:,} chars")
        print(f"   Smallest doc:     {min_chars:,} chars")
        print(f"   Largest doc:      {max_chars:,} chars")

    # =========================================================================
    # STEP 2: Split with our default settings (chunk_size=500, overlap=50)
    # =========================================================================
    print("\n--- Step 2: Splitting with default settings (chunk_size=500, overlap=50) ---")
    chunks = split_documents(documents)
    print(f"   BEFORE: {len(documents)} documents")
    print(f"   AFTER:  {len(chunks)} chunks")
    print(f"   Ratio:  ~{len(chunks) / max(len(documents), 1):.1f} chunks per document")

    if chunks:
        chunk_sizes = [len(c.page_content) for c in chunks]
        print(f"   Chunk sizes — min: {min(chunk_sizes)}, max: {max(chunk_sizes)}, "
              f"avg: {sum(chunk_sizes) // len(chunk_sizes)}")

    # =========================================================================
    # STEP 3: Compare chunk_size = 200, 500, 1000
    # =========================================================================
    # This comparison shows the trade-off visually:
    #   - 200: Many small, focused chunks (high precision, low context)
    #   - 500: Balanced (our choice)
    #   - 1000: Fewer large chunks (more context, less precision)
    # =========================================================================
    print("\n--- Step 3: Comparing chunk sizes (200 vs 500 vs 1000) ---")
    print(f"   {'Chunk Size':<15} {'Overlap':<10} {'Chunks':<10} {'Avg Chars':<12} {'Min':<8} {'Max':<8}")
    print(f"   {'-' * 63}")

    for size in [200, 500, 1000]:
        # Create a temporary splitter with this chunk_size
        temp_splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=50,
            length_function=len,
            is_separator_regex=False,
        )
        temp_chunks = temp_splitter.split_documents(documents)

        if temp_chunks:
            sizes = [len(c.page_content) for c in temp_chunks]
            avg_size = sum(sizes) // len(sizes)
            print(f"   {size:<15} {50:<10} {len(temp_chunks):<10} {avg_size:<12} "
                  f"{min(sizes):<8} {max(sizes):<8}")
        else:
            print(f"   {size:<15} {50:<10} {'0':<10} {'N/A':<12} {'N/A':<8} {'N/A':<8}")

    # =========================================================================
    # STEP 4: Show sample chunks with their metadata
    # =========================================================================
    # Let's pick one document and show how it gets split, so you can see
    # the overlap in action and understand what each chunk looks like.
    # =========================================================================
    print("\n--- Step 4: Sample chunks with metadata ---")

    if chunks:
        # Show the first 3 chunks
        num_samples = min(3, len(chunks))
        for i in range(num_samples):
            chunk = chunks[i]
            print(f"\n   Chunk {i + 1}/{len(chunks)}:")
            print(f"   Metadata: {chunk.metadata}")
            print(f"   Size:     {len(chunk.page_content)} chars")
            print(f"   Content (first 200 chars):")
            # Indent the content for readability
            preview = chunk.page_content[:200]
            for line in preview.split("\n"):
                print(f"     | {line}")
            if len(chunk.page_content) > 200:
                print(f"     | ... ({len(chunk.page_content) - 200} more chars)")

    # =========================================================================
    # STEP 5: Demonstrate overlap between consecutive chunks
    # =========================================================================
    # This shows that the end of chunk N appears at the start of chunk N+1.
    # This overlap is the "safety net" preventing lost information at boundaries.
    # =========================================================================
    print("\n--- Step 5: Demonstrating chunk overlap ---")

    if len(chunks) >= 2:
        # Find two consecutive chunks from the same source document
        overlap_shown = False
        for i in range(len(chunks) - 1):
            c1 = chunks[i]
            c2 = chunks[i + 1]
            # Check if they share the same metadata (came from the same doc)
            if c1.metadata == c2.metadata:
                tail = c1.page_content[-60:]   # Last 60 chars of chunk i
                head = c2.page_content[:60]    # First 60 chars of chunk i+1

                print(f"   Chunk {i + 1} ends with:")
                print(f"     ...{tail!r}")
                print(f"   Chunk {i + 2} starts with:")
                print(f"     {head!r}...")

                # Find the overlapping portion
                # The overlap should be the text that appears at the end of c1
                # AND at the beginning of c2
                overlap_text = ""
                for length in range(min(len(c1.page_content), len(c2.page_content)), 0, -1):
                    if c1.page_content.endswith(c2.page_content[:length]):
                        overlap_text = c2.page_content[:length]
                        break

                if overlap_text:
                    print(f"   Overlapping text ({len(overlap_text)} chars):")
                    print(f"     {overlap_text!r}")
                else:
                    print("   (Overlap split on a separator boundary — no literal text overlap)")

                overlap_shown = True
                break

        if not overlap_shown:
            print("   (No consecutive chunks from the same document found to show overlap)")

    # =========================================================================
    # DONE
    # =========================================================================
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Documents loaded:  {len(documents)}")
    print(f"  Chunks created:    {len(chunks)} (chunk_size=500, overlap=50)")
    print(f"  Splitter used:     RecursiveCharacterTextSplitter")
    print(f"  Next step:         Run src/4_embeddings.py to convert chunks to vectors")
    print("=" * 70)
