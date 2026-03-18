"""
=============================================================================
DOCUMENT LOADER — Loading Data into LangChain Document Objects
=============================================================================

PURPOSE:
    This file teaches you how to LOAD data into LangChain's universal
    format: the Document object. Every RAG pipeline starts here:

        Raw Data (JSON, PDF, CSV, web pages, etc.)
            |
            v
        Document(page_content="...", metadata={...})   <-- THIS FILE
            |
            v
        Text Splitting (chunking)
            |
            v
        Embeddings + Vector Store
            |
            v
        Retrieval + LLM Answer

    We load our processed medical_knowledge_base.json into Document objects
    so the rest of the pipeline can work with them uniformly.

WHY DOCUMENT LOADERS MATTER:
    Real-world data comes in dozens of formats: JSON, PDF, CSV, HTML,
    Word docs, databases, APIs, etc. LangChain provides loaders for
    each format so you don't write parsing boilerplate every time.
    Every loader outputs the SAME thing: a list of Document objects.

WHAT YOU'LL LEARN:
    1. The Document object — LangChain's universal data container
    2. A custom JSON loader for our specific medical knowledge base
    3. Seven different loader techniques (with code examples in comments)

RUN THIS FILE:
    python src/2_document_loader.py

=============================================================================
"""

import sys
import json
from pathlib import Path
from collections import Counter

# =============================================================================
# PATH SETUP — Import project configuration
# =============================================================================
# We need to add the src/ directory to Python's import search path so that
# `from config import PATHS` works regardless of where you run the script from.
#
# sys.path is a list of directories Python searches when you do `import X`.
# By inserting our src/ directory at position 0 (highest priority), Python
# will find config.py there.
#
# Path(__file__).resolve().parent:
#   __file__        = "src/2_document_loader.py"   (this file)
#   .resolve()      = full absolute path
#   .parent         = "src/"  (the directory containing this file)
#
# We insert at index 0 so our config takes priority over any other module
# named "config" that might exist elsewhere in the system.
# =============================================================================

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PATHS


# =============================================================================
# THE DOCUMENT OBJECT — LangChain's Universal Data Container
# =============================================================================
# Every single piece of data in LangChain flows through the Document class.
# Think of it as a standardized envelope: no matter what format the original
# data was in (PDF, CSV, JSON, web page), it all gets converted to Documents.
#
# A Document has exactly TWO fields:
#
#   Document(
#       page_content = "The actual text content...",   # str — the main text
#       metadata     = {"source": "file.pdf", ...}     # dict — info ABOUT the text
#   )
#
# WHY page_content AND metadata?
# ──────────────────────────────
# page_content:
#   - This is the text that gets EMBEDDED (converted to a vector)
#   - This is the text that gets SEARCHED when the user asks a question
#   - This is the text that gets PASSED to the LLM as context
#   - It should be the actual meaningful content you want to retrieve
#
# metadata:
#   - This is information ABOUT the content — not the content itself
#   - It does NOT get embedded or searched by default
#   - But it is INCREDIBLY powerful for:
#
#     1. FILTERING: "Only search documents from category='diagnosis'"
#        vectorstore.similarity_search(query, filter={"category": "diagnosis"})
#
#     2. ATTRIBUTION: "This answer came from page 5 of guidelines.pdf"
#        When showing results, you can cite the exact source.
#
#     3. DEDUPLICATION: Track source file + chunk number to avoid duplicates
#        if you re-process data.
#
#     4. ACCESS CONTROL: Mark documents with access levels, filter at query time
#        metadata={"access_level": "doctor_only"}
#
#     5. TEMPORAL FILTERING: "Only use guidelines from the last 2 years"
#        metadata={"published_date": "2025-01-15"}
#
#     6. DEBUGGING: When retrieval seems wrong, metadata tells you WHERE
#        the retrieved chunk came from so you can investigate.
#
# COMMON METADATA FIELDS:
#   {
#       "source": "data/medical_guide.pdf",    # Where this came from
#       "page": 5,                              # Page number in original
#       "category": "diagnosis",                # Content category
#       "chunk_index": 3,                       # Position in split sequence
#       "doc_type": "hand_written",             # How it was created
#       "created_at": "2025-01-01",             # Timestamp
#   }
#
# EXAMPLE — Creating a Document manually:
#   from langchain_core.documents import Document
#
#   doc = Document(
#       page_content="Diabetes Mellitus Type 2 is a chronic condition...",
#       metadata={
#           "source": "vaidyabarta_knowledge_base",
#           "category": "diagnosis",
#           "subcategory": "endocrine",
#       }
#   )
#   print(doc.page_content)  # "Diabetes Mellitus Type 2 is a chronic condition..."
#   print(doc.metadata)      # {"source": "vaidyabarta_knowledge_base", ...}
#
# =============================================================================

from langchain_core.documents import Document


# =============================================================================
# LOADER TECHNIQUE 1: JSONLoader (from langchain_community)
# =============================================================================
# LangChain's built-in JSONLoader uses jq-style syntax to extract content
# from JSON files. Great when your JSON has a predictable structure.
#
# INSTALL: pip install jq  (required dependency for JSONLoader)
#
# EXAMPLE — Suppose you have data.json:
#   [
#       {"text": "Fever is a symptom...", "type": "symptom"},
#       {"text": "CBC is a blood test...", "type": "test"}
#   ]
#
# CODE:
#   from langchain_community.document_loaders import JSONLoader
#
#   loader = JSONLoader(
#       file_path="data.json",
#       jq_schema=".[].text",           # jq expression to extract content
#       text_content=False,              # False = JSON file (not plain text)
#       metadata_func=lambda record, metadata: {
#           **metadata,
#           "type": record.get("type", "unknown")
#       }
#   )
#   docs = loader.load()
#   # Result: [Document(page_content="Fever is a symptom...", metadata={"type": "symptom"}), ...]
#
# jq SYNTAX CHEAT SHEET:
#   "."           → the whole document
#   ".[]"         → each element in a top-level array
#   ".[].text"    → the "text" field from each array element
#   ".data[].content" → nested: data array → content field
#
# WHY WE DON'T USE IT HERE:
#   JSONLoader expects simpler structures. Our medical_knowledge_base.json
#   has nested metadata dicts that are easier to handle with a custom loader.
#   Also, the `jq` Python package can be tricky to install on some systems.
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 2: TextLoader
# =============================================================================
# The simplest loader — reads an entire text file as ONE Document.
# Perfect for .txt files, markdown, config files, etc.
#
# EXAMPLE:
#   from langchain_community.document_loaders import TextLoader
#
#   loader = TextLoader("notes.txt", encoding="utf-8")
#   docs = loader.load()
#   # Result: [Document(page_content="entire file content...", metadata={"source": "notes.txt"})]
#
# KEY POINTS:
#   - Returns a SINGLE Document (the whole file)
#   - Always specify encoding="utf-8" to avoid UnicodeDecodeError on medical terms
#   - The metadata automatically includes {"source": "path/to/file.txt"}
#   - For large files, you'll NEED to split the Document afterward (next lesson)
#
# WHEN TO USE:
#   - Plain text files, logs, transcripts
#   - Markdown documentation
#   - Any file where you just need the raw text
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 3: PyPDFLoader
# =============================================================================
# Loads PDF files — one Document PER PAGE. This is huge for medical RAG because
# medical guidelines, research papers, and formularies are almost always PDFs.
#
# INSTALL: pip install pypdf
#
# EXAMPLE:
#   from langchain_community.document_loaders import PyPDFLoader
#
#   loader = PyPDFLoader("medical_guidelines.pdf")
#   docs = loader.load()
#   # Result: [
#   #   Document(page_content="Page 1 text...", metadata={"source": "medical_guidelines.pdf", "page": 0}),
#   #   Document(page_content="Page 2 text...", metadata={"source": "medical_guidelines.pdf", "page": 1}),
#   #   ...
#   # ]
#
# KEY POINTS:
#   - Each page becomes a separate Document (great for citations: "See page 5")
#   - metadata["page"] is 0-indexed (page 0 = first page)
#   - Extracts text only — images, tables, and charts are LOST
#   - For scanned PDFs (images of text), you need OCR — use UnstructuredFileLoader instead
#
# ALTERNATIVE PDF LOADERS:
#   - PyMuPDFLoader — faster, better table extraction (pip install pymupdf)
#   - PDFPlumberLoader — best for tables (pip install pdfplumber)
#   - UnstructuredPDFLoader — handles scanned PDFs with OCR
#
# WHEN TO USE:
#   - Medical research papers, clinical guidelines
#   - Drug formularies, lab reference manuals
#   - Any standard text-based PDF
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 4: DirectoryLoader
# =============================================================================
# Loads ALL files from a directory, using the appropriate loader for each type.
# Instead of loading files one by one, point it at a folder and let it work.
#
# EXAMPLE — Load all PDFs from a folder:
#   from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
#
#   loader = DirectoryLoader(
#       path="data/medical_pdfs/",
#       glob="**/*.pdf",           # Pattern: all PDFs, including subdirectories
#       loader_cls=PyPDFLoader,    # Which loader to use for matched files
#       show_progress=True,        # Shows a tqdm progress bar
#       use_multithreading=True,   # Parallel loading — faster for many files
#       max_concurrency=4,         # Number of parallel threads
#   )
#   docs = loader.load()
#   # Result: Documents from ALL PDFs in the directory (and subdirectories)
#
# GLOB PATTERNS:
#   "**/*.pdf"    → All PDFs in any subdirectory
#   "*.txt"       → Only .txt files in the top directory (not subdirs)
#   "**/*.{pdf,txt}" → Won't work! Use separate loaders or a custom glob.
#   "reports_*.pdf"  → Only PDFs starting with "reports_"
#
# EXAMPLE — Load mixed file types with TextLoader:
#   loader = DirectoryLoader(
#       path="data/notes/",
#       glob="**/*.txt",
#       loader_cls=TextLoader,
#       loader_kwargs={"encoding": "utf-8"},  # Pass args to the sub-loader
#   )
#
# WHEN TO USE:
#   - You have a folder full of documents to ingest
#   - Batch processing during initial setup
#   - Building a knowledge base from multiple files
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 5: CSVLoader
# =============================================================================
# Loads CSV files — one Document PER ROW. Each row becomes a Document whose
# page_content combines all (or selected) columns into a readable string.
#
# EXAMPLE — Suppose you have patients.csv:
#   name,age,diagnosis
#   "John",45,"Hypertension"
#   "Jane",32,"Diabetes Type 2"
#
# CODE:
#   from langchain_community.document_loaders import CSVLoader
#
#   loader = CSVLoader(
#       file_path="patients.csv",
#       encoding="utf-8",
#       csv_args={                      # Passed to Python's csv.DictReader
#           "delimiter": ",",
#           "quotechar": '"',
#       },
#       # Optional: only use specific columns for page_content
#       # source_column="name",         # Use "name" column as metadata["source"]
#       # metadata_columns=["age"],     # Move "age" to metadata instead of content
#   )
#   docs = loader.load()
#   # Result: [
#   #   Document(
#   #       page_content="name: John\nage: 45\ndiagnosis: Hypertension",
#   #       metadata={"source": "patients.csv", "row": 0}
#   #   ),
#   #   Document(
#   #       page_content="name: Jane\nage: 32\ndiagnosis: Diabetes Type 2",
#   #       metadata={"source": "patients.csv", "row": 1}
#   #   ),
#   # ]
#
# KEY POINTS:
#   - page_content format: "column_name: value\ncolumn_name: value\n..."
#   - Each row gets a "row" number in metadata (0-indexed)
#   - Great for structured data like lab results, medication lists, patient info
#   - For very large CSVs (millions of rows), consider using pandas + custom loader
#
# WHEN TO USE:
#   - Lab reference ranges, medication databases
#   - Patient demographics (anonymized!)
#   - Any tabular data you want searchable
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 6: WebBaseLoader
# =============================================================================
# Loads content from web URLs — scrapes the page and extracts text.
# Great for pulling in online medical resources, guidelines, or references.
#
# INSTALL: pip install beautifulsoup4
#
# EXAMPLE — Load a single web page:
#   from langchain_community.document_loaders import WebBaseLoader
#
#   loader = WebBaseLoader(
#       web_paths=["https://medlineplus.gov/diabetes.html"],
#       # Optional: customize parsing with BeautifulSoup kwargs
#       bs_kwargs={
#           "parse_only": SoupStrainer("article"),  # Only parse <article> tags
#       },
#       # Optional: add request headers (some sites block bots)
#       requests_kwargs={
#           "headers": {"User-Agent": "MedicalRAGBot/1.0"},
#           "timeout": 30,
#       },
#   )
#   docs = loader.load()
#   # Result: [Document(page_content="extracted text...", metadata={"source": "https://..."})]
#
# EXAMPLE — Load MULTIPLE pages:
#   loader = WebBaseLoader(
#       web_paths=[
#           "https://medlineplus.gov/diabetes.html",
#           "https://medlineplus.gov/hypertension.html",
#           "https://medlineplus.gov/asthma.html",
#       ]
#   )
#   docs = loader.load()  # Returns 3 Documents (one per URL)
#
# KEY POINTS:
#   - Uses BeautifulSoup under the hood for HTML parsing
#   - Raw HTML tags are stripped — you get clean text
#   - JavaScript-rendered content WON'T be captured (use Playwright loader for that)
#   - metadata["source"] = the URL, great for attribution
#   - Be respectful: don't scrape too fast, check robots.txt
#
# WHEN TO USE:
#   - Medical reference sites (MedlinePlus, WHO guidelines)
#   - Drug databases (rxlist.com, drugs.com — check terms of service!)
#   - Research paper abstracts from PubMed
#   - Building a knowledge base from online sources
# =============================================================================


# =============================================================================
# LOADER TECHNIQUE 7: UnstructuredFileLoader
# =============================================================================
# The "kitchen sink" loader — handles almost ANY file format by using the
# Unstructured library. If you don't know the file type, try this first.
#
# INSTALL: pip install unstructured
#   For specific formats, you may also need:
#     pip install unstructured[pdf]     — PDF support with OCR
#     pip install unstructured[docx]    — Word documents
#     pip install unstructured[pptx]    — PowerPoint presentations
#     pip install unstructured[xlsx]    — Excel spreadsheets
#     pip install unstructured[all-docs] — everything
#
# EXAMPLE:
#   from langchain_community.document_loaders import UnstructuredFileLoader
#
#   loader = UnstructuredFileLoader(
#       file_path="patient_report.docx",
#       mode="elements",    # "single" = one Document, "elements" = split by type
#       # mode="single"     # Entire file as one Document (simpler)
#       # mode="elements"   # Each paragraph/table/header as separate Document
#   )
#   docs = loader.load()
#   # With mode="elements":
#   # [
#   #   Document(page_content="Patient Report", metadata={"category": "Title"}),
#   #   Document(page_content="Patient presented with...", metadata={"category": "NarrativeText"}),
#   #   Document(page_content="Lab Results:", metadata={"category": "Title"}),
#   #   ...
#   # ]
#
# SUPPORTED FORMATS:
#   .txt, .pdf, .docx, .pptx, .xlsx, .html, .md, .rst, .rtf, .odt,
#   .epub, .eml, .msg, .csv, .tsv, .xml, .json, and more!
#
# KEY POINTS:
#   - "elements" mode gives you structured chunks (paragraphs, titles, tables)
#   - "single" mode gives the whole file as one Document
#   - Can do OCR on scanned PDFs (extracts text from images)
#   - Heaviest dependency — installs many sub-packages
#   - Slowest loader, but handles the most formats
#
# WHEN TO USE:
#   - Word documents (.docx) — clinical notes, discharge summaries
#   - Scanned PDFs that need OCR
#   - Mixed file types where you want one loader to handle everything
#   - PowerPoint presentations from medical conferences
# =============================================================================


# =============================================================================
# OUR CUSTOM LOADER — Loading medical_knowledge_base.json
# =============================================================================
# Why a custom loader instead of JSONLoader?
#
#   1. Our JSON structure is specific: each entry has "page_content" and
#      "metadata" at the top level — this maps DIRECTLY to Document fields.
#   2. No need for jq expressions or complex extraction logic.
#   3. We can add validation, error handling, and statistics.
#   4. Educational: seeing the raw loading logic helps you understand what
#      ALL loaders do under the hood — they just read files and create
#      Document objects.
#
# Under the hood, EVERY LangChain loader does exactly this:
#   1. Open/parse the source data (file, URL, database, etc.)
#   2. Extract text content and metadata from each record
#   3. Create Document(page_content=text, metadata=meta) for each
#   4. Return a list of Documents
#
# Our JSON structure (from prepare_data.py):
#   [
#       {
#           "page_content": "Diabetes Mellitus Type 2: A chronic metabolic...",
#           "metadata": {
#               "source": "vaidyabarta_knowledge_base",
#               "category": "diagnosis",
#               "subcategory": "endocrine",
#               "doc_type": "hand_written"
#           }
#       },
#       ...
#   ]
# =============================================================================


def load_medical_knowledge_base(file_path: str = None) -> list[Document]:
    """
    Load the processed medical knowledge base JSON into LangChain Documents.

    This function reads our custom JSON file where each entry already has
    "page_content" and "metadata" fields, and converts them into proper
    LangChain Document objects.

    Args:
        file_path: Path to the JSON file. Defaults to PATHS["knowledge_base"]
                   from config.py if not provided.

    Returns:
        List of Document objects ready for text splitting and embedding.

    Raises:
        FileNotFoundError: If the JSON file doesn't exist (with helpful message).
        json.JSONDecodeError: If the JSON file is malformed.
        KeyError: If an entry is missing required fields.
    """

    # -------------------------------------------------------------------------
    # Step 1: Resolve the file path
    # -------------------------------------------------------------------------
    # We allow passing a custom path for testing, but default to the config path.
    # Path() converts strings to pathlib objects for cross-platform handling.
    # -------------------------------------------------------------------------
    if file_path is None:
        file_path = PATHS["knowledge_base"]
    else:
        file_path = Path(file_path)

    # -------------------------------------------------------------------------
    # Step 2: Verify the file exists — fail fast with a helpful error
    # -------------------------------------------------------------------------
    # In production code, always validate inputs early. A clear error message
    # now saves 30 minutes of debugging later. This is called "defensive
    # programming" or "fail fast" — if something is wrong, stop immediately
    # with an understandable message rather than crashing deep in the code
    # with a cryptic traceback.
    # -------------------------------------------------------------------------
    if not file_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at: {file_path}\n"
            f"Run this first: python scripts/prepare_data.py\n"
            f"That script creates the processed knowledge base from raw data."
        )

    # -------------------------------------------------------------------------
    # Step 3: Read and parse the JSON file
    # -------------------------------------------------------------------------
    # json.load() reads a file object and parses JSON into Python objects:
    #   JSON array  → Python list
    #   JSON object → Python dict
    #   JSON string → Python str
    #   JSON number → Python int/float
    #   JSON null   → Python None
    #
    # encoding="utf-8" ensures medical terms with special characters
    # (like "Sjögren's syndrome" or "naïve") are handled correctly.
    # -------------------------------------------------------------------------
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # -------------------------------------------------------------------------
    # Step 4: Validate the data structure
    # -------------------------------------------------------------------------
    # We expect a list of dicts. If someone accidentally saves a single dict
    # or a string, we catch it here rather than getting a confusing error later.
    # -------------------------------------------------------------------------
    if not isinstance(raw_data, list):
        raise TypeError(
            f"Expected a JSON array (list), got {type(raw_data).__name__}.\n"
            f"The knowledge base file should contain a JSON array of objects."
        )

    # -------------------------------------------------------------------------
    # Step 5: Convert each JSON entry to a LangChain Document
    # -------------------------------------------------------------------------
    # This is the core of what EVERY loader does:
    #   raw data → Document(page_content=..., metadata=...)
    #
    # We iterate through each entry, extract the content and metadata, and
    # create a Document object. We also add a "doc_index" to metadata so we
    # can trace back to the original position in the JSON array if needed.
    # -------------------------------------------------------------------------
    documents = []

    for index, entry in enumerate(raw_data):
        # Validate that each entry has the required fields
        if "page_content" not in entry:
            raise KeyError(
                f"Entry at index {index} is missing 'page_content' field.\n"
                f"Each entry must have: {{'page_content': '...', 'metadata': {{...}}}}\n"
                f"Got keys: {list(entry.keys())}"
            )

        # Extract page_content — the actual text that will be embedded/searched
        content = entry["page_content"]

        # Extract metadata — default to empty dict if not provided
        # .get() with a default is safer than entry["metadata"] which would
        # crash if the key is missing. Defensive programming again!
        metadata = entry.get("metadata", {})

        # Add the index so we can trace this Document back to the JSON array
        # This is useful for debugging: "Document 42 had weird retrieval results"
        # → you can go look at raw_data[42] to see the original entry.
        metadata["doc_index"] = index

        # Create the Document object — this is what LangChain works with
        # everywhere downstream: text splitters, embeddings, vector stores,
        # retrievers, and chains all expect Document objects.
        doc = Document(
            page_content=content,
            metadata=metadata,
        )

        documents.append(doc)

    return documents


# =============================================================================
# SUMMARY: CHOOSING THE RIGHT LOADER
# =============================================================================
#
# ┌───────────────────────────┬────────────────────────────────────────────────┐
# │ Data Format               │ Recommended Loader                            │
# ├───────────────────────────┼────────────────────────────────────────────────┤
# │ .json (structured)        │ JSONLoader or custom loader (like ours)       │
# │ .txt, .md                 │ TextLoader                                    │
# │ .pdf (text-based)         │ PyPDFLoader or PyMuPDFLoader                  │
# │ .pdf (scanned/images)     │ UnstructuredFileLoader with OCR               │
# │ .csv, .tsv                │ CSVLoader                                     │
# │ .docx (Word)              │ UnstructuredFileLoader or Docx2txtLoader      │
# │ .html (local files)       │ BSHTMLLoader or UnstructuredHTMLLoader        │
# │ Web pages (URLs)          │ WebBaseLoader                                 │
# │ Folder of files           │ DirectoryLoader (wraps any other loader)      │
# │ Unknown/mixed formats     │ UnstructuredFileLoader (handles almost all)   │
# │ Database (SQL)            │ SQLDatabaseLoader                             │
# │ Notion / Confluence       │ NotionDBLoader / ConfluenceLoader             │
# │ Google Drive              │ GoogleDriveLoader                             │
# │ YouTube transcripts       │ YoutubeLoader                                 │
# └───────────────────────────┴────────────────────────────────────────────────┘
#
# GENERAL ADVICE:
#   - Start with the specific loader for your format (PyPDFLoader for PDFs)
#   - If that doesn't work well, try UnstructuredFileLoader as a fallback
#   - For custom formats, write a custom loader (like we did above) — it's easy!
#   - Always check metadata after loading — good metadata makes retrieval better
#
# =============================================================================


# =============================================================================
# MAIN — Load, inspect, and print statistics about our documents
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Document Loader — Medical Knowledge Base")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # Step 1: Load the documents
    # -------------------------------------------------------------------------
    print(f"\nLoading from: {PATHS['knowledge_base']}")
    try:
        docs = load_medical_knowledge_base()
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease run: python scripts/prepare_data.py")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # Step 2: Print overall count
    # -------------------------------------------------------------------------
    # len(docs) tells us how many Document objects we have. Each one will
    # eventually become one or more chunks after text splitting.
    # -------------------------------------------------------------------------
    print(f"\nTotal documents loaded: {len(docs)}")

    # -------------------------------------------------------------------------
    # Step 3: Show the first document — content and metadata
    # -------------------------------------------------------------------------
    # Inspecting the first document helps verify everything loaded correctly.
    # We truncate page_content to 500 chars so the output stays readable.
    # -------------------------------------------------------------------------
    if docs:
        first_doc = docs[0]

        print("\n" + "-" * 60)
        print("  First Document")
        print("-" * 60)

        # Show page_content (truncated for readability)
        content_preview = first_doc.page_content[:500]
        if len(first_doc.page_content) > 500:
            content_preview += "..."
        print(f"\npage_content ({len(first_doc.page_content)} chars):")
        print(content_preview)

        # Show metadata — this is the structured info ABOUT the document
        print(f"\nmetadata:")
        for key, value in first_doc.metadata.items():
            print(f"  {key}: {value}")

    # -------------------------------------------------------------------------
    # Step 4: Metadata statistics — understand the distribution of our data
    # -------------------------------------------------------------------------
    # Counter is from Python's collections module. It counts occurrences:
    #   Counter(["a", "b", "a", "a"]) → Counter({"a": 3, "b": 1})
    #   .most_common() returns items sorted by count (highest first)
    #
    # This helps us understand our knowledge base:
    #   - How many documents per category (diagnosis, symptom, test, etc.)?
    #   - How many hand-written vs template-based documents?
    #   - What subcategories exist?
    #
    # Good metadata distribution = better retrieval. If 90% of docs are in
    # one category, filtered searches for other categories will have fewer
    # results, which means lower answer quality for those topics.
    # -------------------------------------------------------------------------
    if docs:
        print("\n" + "-" * 60)
        print("  Metadata Statistics")
        print("-" * 60)

        # Collect all metadata keys that appear across documents
        all_metadata_keys = set()
        for doc in docs:
            all_metadata_keys.update(doc.metadata.keys())

        print(f"\nMetadata fields found: {sorted(all_metadata_keys)}")

        # Show distribution for each metadata field (except doc_index which is unique)
        for key in sorted(all_metadata_keys):
            if key == "doc_index":
                continue  # Skip — every doc has a unique index, not useful to count

            # Count how many documents have each value for this field
            values = [doc.metadata.get(key, "N/A") for doc in docs]
            counter = Counter(values)

            print(f"\n  {key}:")
            for value, count in counter.most_common():
                # Calculate percentage for easy comparison
                pct = (count / len(docs)) * 100
                print(f"    {value}: {count} ({pct:.1f}%)")

    # -------------------------------------------------------------------------
    # Step 5: Content length statistics
    # -------------------------------------------------------------------------
    # Understanding document lengths matters for the NEXT step (text splitting).
    # If documents vary wildly in length, you'll need different chunking strategies.
    # Very short docs might not need splitting; very long ones definitely do.
    # -------------------------------------------------------------------------
    if docs:
        print("\n" + "-" * 60)
        print("  Content Length Statistics")
        print("-" * 60)

        lengths = [len(doc.page_content) for doc in docs]
        print(f"\n  Total documents: {len(lengths)}")
        print(f"  Shortest: {min(lengths)} chars")
        print(f"  Longest:  {max(lengths)} chars")
        print(f"  Average:  {sum(lengths) / len(lengths):.0f} chars")
        print(f"  Total:    {sum(lengths):,} chars")

        # Show a simple histogram of content lengths using text bars
        # This gives a quick visual of the distribution
        brackets = [
            (0, 200, "0-200"),
            (200, 500, "200-500"),
            (500, 1000, "500-1K"),
            (1000, 2000, "1K-2K"),
            (2000, 5000, "2K-5K"),
            (5000, float("inf"), "5K+"),
        ]
        print(f"\n  Length distribution:")
        for low, high, label in brackets:
            count = sum(1 for length in lengths if low <= length < high)
            bar = "#" * (count * 2)  # Scale: each # = 0.5 documents
            print(f"    {label:>8}: {count:>4} {bar}")

    print("\n" + "=" * 60)
    print("  Next: Run src/3_text_splitter.py to learn chunking")
    print("=" * 60)
