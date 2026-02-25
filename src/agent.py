"""
LangGraph RAG agent for the H&M Product Assistant.

Graph nodes:
  classify  →  determine whether the query is a specific product question
               or a product recommendation request.
  retrieve  →  semantic search ChromaDB for the top-k most relevant products.
  generate  →  answer using GPT-4o-mini, grounded strictly in retrieved products.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from src.config import (
    CHAT_MODEL,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    TOP_K,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    query: str
    intent: Literal["specific_product", "recommendation"]
    context: list[str]   # retrieved product strings
    answer: str


# ---------------------------------------------------------------------------
# Shared resources (initialised once)
# ---------------------------------------------------------------------------

_embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
_llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)


def _get_vectorstore() -> Chroma:
    """Return the persisted ChromaDB collection."""
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=_embeddings,
        persist_directory=str(CHROMA_DIR),
    )


# ---------------------------------------------------------------------------
# Node: classify
# ---------------------------------------------------------------------------

_CLASSIFY_SYSTEM = """You are a query classifier for a fashion retail assistant.
Classify the customer query into exactly one of these two categories:

  specific_product  – The customer is asking about a specific product, its details,
                      price, availability, colour, or any factual attribute.
  recommendation    – The customer is asking for suggestions or recommendations based
                      on their needs, preferences, occasion, or style.

Reply with ONLY the category label — nothing else."""


def classify(state: AgentState) -> AgentState:
    """Classify the query intent."""
    response = _llm.invoke(
        [
            SystemMessage(content=_CLASSIFY_SYSTEM),
            HumanMessage(content=state["query"]),
        ]
    )
    raw = response.content.strip().lower()
    intent: Literal["specific_product", "recommendation"] = (
        "recommendation" if "recommendation" in raw else "specific_product"
    )
    return {**state, "intent": intent}


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------

def retrieve(state: AgentState) -> AgentState:
    """Semantic search ChromaDB for the most relevant products."""
    vectorstore = _get_vectorstore()
    docs = vectorstore.similarity_search(state["query"], k=TOP_K)
    context = [doc.page_content for doc in docs]
    return {**state, "context": context}


# ---------------------------------------------------------------------------
# Node: generate
# ---------------------------------------------------------------------------

_SPECIFIC_SYSTEM = """You are a helpful H&M customer service assistant.
Answer the customer's question using ONLY the product information provided below.
Include relevant details such as price, colour, and a product link where available.
If the answer cannot be found in the provided products, say so politely and do not
make up information.

Retrieved products:
{context}"""

_RECOMMENDATION_SYSTEM = """You are a helpful H&M personal shopping assistant.
Based on the customer's request, recommend the most suitable products from the list
below. Explain briefly why each recommendation fits their needs.
Only recommend products from the list provided — do not invent products.
If none of the products are a good fit, say so honestly.

Retrieved products:
{context}"""


def generate(state: AgentState) -> AgentState:
    """Generate a response grounded in the retrieved products."""
    context_text = "\n\n---\n\n".join(state["context"])

    if state["intent"] == "recommendation":
        system_prompt = _RECOMMENDATION_SYSTEM.format(context=context_text)
    else:
        system_prompt = _SPECIFIC_SYSTEM.format(context=context_text)

    response = _llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["query"]),
        ]
    )
    return {**state, "answer": response.content.strip()}


# ---------------------------------------------------------------------------
# Build the LangGraph
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)

    graph.add_edge(START, "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


# Compiled graph — import this in other modules
agent = _build_graph()


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def ask(query: str) -> str:
    """Run a single query through the agent and return the answer string."""
    initial_state: AgentState = {
        "query": query,
        "intent": "specific_product",  # overwritten by classify node
        "context": [],
        "answer": "",
    }
    result = agent.invoke(initial_state)
    return result["answer"]
