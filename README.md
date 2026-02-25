# H&M Product Assistant

A RAG-powered conversational assistant built with **LangGraph**, **ChromaDB**, and **GPT-4o-mini**. It answers specific customer product questions and provides personalised recommendations — grounded strictly in the product catalogue.

## Features

- **Specific product Q&A** — ask about price, colour, availability, or product details
- **Personalised recommendations** — describe your needs and get tailored suggestions
- **Strictly catalogue-grounded** — the agent will not invent or hallucinate products
- **Fully local vector store** — ChromaDB persists embeddings on disk; no external DB needed

## Architecture

```
User Query
    │
    ▼
┌─────────┐      classifies intent
│classify │  ──────────────────────────┐
└─────────┘                            │
                                       ▼
                              ┌──────────────┐
                              │   retrieve   │  semantic search → top 5 products
                              └──────────────┘
                                       │
                                       ▼
                              ┌──────────────┐
                              │   generate   │  GPT-4o-mini answers from context
                              └──────────────┘
                                       │
                                       ▼
                                    Answer
```

The agent uses a **3-node LangGraph graph**:
1. `classify` — determines whether the query is a specific product question or a recommendation request
2. `retrieve` — performs semantic similarity search against ChromaDB
3. `generate` — GPT-4o-mini formulates a response grounded in the retrieved products

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| Vector store | [ChromaDB](https://www.trychroma.com/) |
| Embeddings | OpenAI `text-embedding-3-small` |
| Chat model | OpenAI `gpt-4o-mini` |
| Data | H&M product catalogue (CSV) |

## Project Structure

```
├── Data/
│   └── handm_products.csv   # Product catalogue (not included — add your own)
├── src/
│   ├── config.py            # Model names, paths, constants
│   ├── ingest.py            # CSV → embeddings → ChromaDB
│   └── agent.py             # LangGraph RAG graph
├── main.py                  # Interactive REPL for testing
├── requirements.txt
└── .env                     # Your OpenAI API key (not committed)
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Add your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-api-key-here
```

### 4. Add your product CSV

Place your product CSV at `Data/handm_products.csv`. It should have these columns:

| Column | Description |
|---|---|
| `productId` | Unique product identifier |
| `productName` | Product name |
| `url` | Product page URL |
| `price` | Price (numeric) |
| `colorName` | Colour |
| `newArrival` | TRUE / FALSE |
| `mainCatCode` | Category code (e.g. `men_shoes_dressed`) |
| `details` | Full product description |

### 5. Ingest the product data

```bash
python src/ingest.py
```

This embeds every product and persists the vector store to `chroma_db/`. Re-run with `--force` to rebuild from scratch.

### 6. Run the assistant

```bash
python main.py
```

## Example Queries

```
You: Do you have black derby shoes?
You: I need something warm and casual for around the house — what do you recommend?
You: What are the new arrivals in mens footwear?
You: How much do the pile-lined slippers cost?
```
