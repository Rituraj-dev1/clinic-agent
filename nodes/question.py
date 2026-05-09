"""
Question-answering node using RAG.

Retrieves relevant context from the Chroma vector store and
uses the LLM to generate a grounded answer.
"""

import logging
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from state import ClinicState
from config import load_system_prompt, CHROMA_DIR, EMBEDDING_MODEL, RAG_TOP_K

logger = logging.getLogger("clinic_agent.question")

# ──────────────────────────────────────────────
# Vector Store (lazy-loaded singleton)
# ──────────────────────────────────────────────

_vectorstore = None


def _get_vectorstore():
    """
    Lazy-load the Chroma vector store.

    This avoids loading embeddings at import time, which would slow
    down startup and cause issues if the DB doesn't exist yet.
    """
    global _vectorstore
    if _vectorstore is None:
        try:
            from langchain_chroma import Chroma
            from langchain_community.embeddings import SentenceTransformerEmbeddings

            embeddings = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)
            _vectorstore = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=embeddings,
            )
            logger.info("Loaded Chroma vector store from '%s'", CHROMA_DIR)
        except Exception as e:
            logger.error("Failed to load vector store: %s", e)
            _vectorstore = None

    return _vectorstore


# ──────────────────────────────────────────────
# Graph Node
# ──────────────────────────────────────────────


def handle_question(state: ClinicState, llm) -> ClinicState:
    """
    Answer a user's question using RAG context + LLM.

    Falls back to a plain LLM answer if RAG is unavailable.
    """
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    if not last_user_msg.strip():
        state["messages"].append(
            AIMessage(content="I'm sorry, I didn't catch that. Could you repeat your question?")
        )
        return state

    # ── Retrieve context from RAG ──
    context = ""
    vectorstore = _get_vectorstore()
    if vectorstore is not None:
        try:
            docs = vectorstore.similarity_search(last_user_msg, k=RAG_TOP_K)
            if docs:
                context = "\n\n".join(doc.page_content for doc in docs)
                logger.debug("RAG retrieved %d documents", len(docs))
        except Exception as e:
            logger.warning("RAG retrieval failed: %s — answering without context.", e)

    # ── Build prompt ──
    system_prompt = load_system_prompt()

    if context:
        full_prompt = (
            f"{system_prompt}\n\n"
            f"Use the following clinic information to answer the patient's question:\n\n"
            f"{context}"
        )
    else:
        full_prompt = system_prompt

    # ── Generate answer ──
    try:
        response = llm.invoke([
            SystemMessage(content=full_prompt),
            *state["messages"],
        ])
        answer = response.content.strip()
    except Exception as e:
        logger.error("LLM call failed during question answering: %s", e)
        answer = (
            "I'm sorry, I'm having trouble answering right now. "
            "Please call us at 022-12345678 for immediate help."
        )

    state["messages"].append(AIMessage(content=answer))
    return state
