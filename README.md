# Medical Q&A RAG Agent

A medical question-answering system built with LangChain, demonstrating RAG (Retrieval Augmented Generation), custom tools, conversation memory, and agents. Uses VaidyaBarta medical data (symptoms, diagnoses, tests, history).

> **Disclaimer:** This is an educational project. Not for real medical diagnosis. Always consult a healthcare professional.

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| LLM | Llama 3.3 70B via Groq | Free tier, fast, 70B quality, tool calling |
| Embeddings | all-MiniLM-L6-v2 (HuggingFace) | Free, local, no API key, ~90MB |
| Vector Store | FAISS | No server needed, single file, fast |
| Memory | RunnableWithMessageHistory | LCEL-native, modern approach |
| Agent | create_tool_calling_agent | Native tool calling support |

## Quick Start

```bash
# 1. Create virtual environment
cd medical_rag_agent
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up API key
cp .env.example .env
# Edit .env and add your Groq API key (free: https://console.groq.com/keys)

# 4. Prepare data
python scripts/prepare_data.py

# 5. Run the interactive app
python src/10_main.py
```

## Learning Path (read files 1→10)

Each file in `src/` builds on the previous one. Read them in order for a progressive LangChain tutorial:

| # | File | Concept | What You Learn |
|---|---|---|---|
| - | `scripts/prepare_data.py` | Data Enrichment | Transform flat JSON → rich RAG documents |
| - | `src/config.py` | Configuration | Environment setup, LLM + embedding initialization |
| 1 | `src/1_basic_chain.py` | LCEL Basics | Pipe syntax, prompts, output parsers, Runnables |
| 2 | `src/2_document_loader.py` | Document Loading | 7 loader types, Document object, metadata |
| 3 | `src/3_text_splitter.py` | Chunking | 6 splitter types, chunk_size trade-offs |
| 4 | `src/4_embeddings.py` | Embeddings | Semantic vectors, cosine similarity, 5 providers |
| 5 | `src/5_vector_store.py` | Vector Store | FAISS, 6 store options, retriever search types |
| 6 | `src/6_rag_chain.py` | RAG Chain | LCEL RAG, 4 document strategies, source citations |
| 7 | `src/7_memory.py` | Memory | Old vs new memory, session management, contextualization |
| 8 | `src/8_tools.py` | Custom Tools | 4 tool creation methods, fuzzy search, LLM binding |
| 9 | `src/9_agent.py` | Agent | Tool-calling agent, AgentExecutor, RAG-as-tool |
| 10 | `src/10_main.py` | Full App | Interactive terminal app combining everything |

Every file has `if __name__ == "__main__"` — run each one individually to see that concept in action.

## Architecture

```
User Input + Session ID
        |
        v
┌─────────────────────────────┐
│  RunnableWithMessageHistory  │  ← session-based memory
└──────────────┬──────────────┘
               v
┌─────────────────────────────┐
│       AgentExecutor          │  ← ReAct loop (think → act → observe)
│  create_tool_calling_agent   │
└──────────────┬──────────────┘
               |
    ┌──────────┼──────────┬──────────────┐
    v          v          v              v
search_    search_    lookup_       get_diagnosis_
medical_   symptoms   medical_      info
knowledge  (fuzzy)    test          (structured)
(RAG tool)            (keyword)     (Pydantic input)
    |
    v
┌──────────────────────────┐
│  RAG Chain (LCEL)         │
│  retriever | format_docs  │
│  → prompt → LLM → parser │
│  (FAISS)   (Groq) (Str)  │
└──────────────────────────┘
```

## Project Structure

```
medical_rag_agent/
├── .env.example              # API key template
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                  # VaidyaBarta JSON files (591 symptoms, 730 diagnoses, 1896 tests, 225 history)
│   ├── processed/            # Enriched documents for RAG (generated)
│   └── medical_books/        # Placeholder for future PDF expansion
├── scripts/
│   └── prepare_data.py       # Data enrichment pipeline
├── src/
│   ├── config.py             # Central configuration
│   ├── 1_basic_chain.py      # LCEL fundamentals
│   ├── 2_document_loader.py  # Document loading
│   ├── 3_text_splitter.py    # Text chunking
│   ├── 4_embeddings.py       # Embedding models
│   ├── 5_vector_store.py     # FAISS vector store
│   ├── 6_rag_chain.py        # RAG chain
│   ├── 7_memory.py           # Conversation memory
│   ├── 8_tools.py            # Custom tools
│   ├── 9_agent.py            # Full agent
│   └── 10_main.py            # Interactive app
└── vectorstore/              # FAISS index (generated)
```

## Sample Interaction

```
🏥 Medical Q&A Assistant (VaidyaBarta)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You: What causes diabetes?

🔧 Tools used: search_medical_knowledge

🤖 Assistant: Diabetes Mellitus Type 2 is a chronic metabolic disorder
characterized by insulin resistance and progressive beta-cell dysfunction...
Risk factors include family history, obesity (BMI ≥25), sedentary lifestyle...

You: What tests should I order for it?

🔧 Tools used: lookup_medical_test, search_medical_knowledge

🤖 Assistant: Based on our previous discussion about diabetes, the key
diagnostic tests include: Fasting Blood Sugar (FBS ≥126 mg/dL), HbA1c (≥6.5%),
Oral Glucose Tolerance Test (OGTT)...
```

## Verification

```bash
# Test individual components
python src/1_basic_chain.py     # LCEL basics
python src/5_vector_store.py    # Build FAISS index
python src/6_rag_chain.py       # RAG chain
python src/8_tools.py           # Tool testing
python src/9_agent.py           # Agent with tools

# Full app
python src/10_main.py           # Interactive Q&A
```

## Groq Free Tier Limits

- 30 requests/minute
- 14,400 requests/day
- If you hit rate limits, the app auto-retries after a short wait

Get your free key: https://console.groq.com/keys
