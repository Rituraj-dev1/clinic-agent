"""
Centralized configuration for the Clinic Agent.

All constants, model settings, and environment loading live here.
"""

import os
import logging
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Logging

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

# Silence noisy third-party loggers
for _noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers", "huggingface_hub", "googleapiclient.discovery"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger("clinic_agent")

# Model Settings

MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")

# How many times to retry an LLM call on transient failures
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Intent Classification

VALID_INTENTS = {"booking", "question"}
FALLBACK_INTENT = "question"

# RAG Settings

KNOWLEDGE_FILE = os.getenv("KNOWLEDGE_FILE", "clinic_knowledge.txt")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))

# Calendar Settings

CLINIC_CALENDAR_ID = os.getenv("CLINIC_CALENDAR_ID", "")
GOOGLE_CREDENTIALS_FILE = os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json")
APPOINTMENT_DURATION_MINUTES = int(os.getenv("APPOINTMENT_DURATION_MINUTES", "30"))
TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")

# Telegram

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")

# Doctor Configuration
# When this becomes multi-tenant, these will load from the database instead.

from datetime import time as _time

DOCTOR_SCHEDULES = {
    "dr. priya sharma": {
        "days": {0, 2, 4},  # Mon, Wed, Fri
        "start": _time(9, 0),
        "end": _time(17, 0),
    },
    "dr. arjun mehta": {
        "days": {1, 3, 5},  # Tue, Thu, Sat
        "start": _time(10, 0),
        "end": _time(18, 0),
    },
}

# Google Calendar color IDs (1-11) per doctor
DOCTOR_COLORS = {
    "dr. priya sharma": "9",    # Blueberry
    "dr. arjun mehta": "5",     # Banana (yellow)
}

# Keywords used by resolve_doctor() to match informal references to a canonical name
DOCTOR_KEYWORDS = {
    "dr. priya sharma": {"sharma", "priya", "female", "general", "physician", "gp"},
    "dr. arjun mehta": {"mehta", "arjun", "male", "paediatric", "pediatric", "paediatrician", "pediatrician", "child"},
}

# System Prompt

SYSTEM_PROMPT_FILE = os.getenv("SYSTEM_PROMPT_FILE", "systemPromt.txt")


def load_system_prompt() -> str:
    """Load the system prompt from disk, with a sensible fallback."""
    try:
        with open(SYSTEM_PROMPT_FILE, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        logger.warning(
            "System prompt file '%s' not found — using default prompt.",
            SYSTEM_PROMPT_FILE,
        )
        return (
            "You are the AI receptionist for Sunrise Clinic. "
            "Answer questions about the clinic warmly and helpfully."
        )


# LLM Factory

def create_llm() -> ChatGroq:
    """Create the primary LLM instance with retry configuration."""
    return ChatGroq(
        model=MODEL_NAME,
        max_retries=LLM_MAX_RETRIES,
    )
