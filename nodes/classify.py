import logging
from langchain_core.messages import HumanMessage, SystemMessage

from state import ClinicState
from config import VALID_INTENTS, FALLBACK_INTENT

logger = logging.getLogger("clinic_agent.classify")

# Intent Parser

CLASSIFY_SYSTEM_PROMPT = (
    "Classify the user's message intent as exactly one word.\n\n"
    "'booking' — the user wants to CREATE or SCHEDULE a new appointment. "
    "They are providing details like their name, preferred doctor, date, or reason.\n\n"
    "'question' — EVERYTHING else. This includes asking about clinic hours, services, "
    "prices, doctors, policies, OR asking questions about an existing/recent booking "
    "(e.g. 'when is my slot?', 'which doctor did I get?', 'can I reschedule?').\n\n"
    "Respond with ONLY the single word — nothing else."
)


def parse_intent(raw: str) -> str:

    cleaned = raw.strip().lower()

    if cleaned in VALID_INTENTS:
        return cleaned

    for intent in VALID_INTENTS:
        if intent in cleaned:
            logger.info(
                "Fuzzy-matched intent '%s' from raw response: %r",
                intent,
                raw,
            )
            return intent

    logger.warning(
        "Could not parse intent from LLM response: %r — falling back to '%s'",
        raw,
        FALLBACK_INTENT,
    )
    return FALLBACK_INTENT


# Graph Node

def classify_intent(state: ClinicState, llm) -> ClinicState:

    # Once we're in the booking loop, don't re-classify
    if state["intent"] == "booking":
        return state

    last_message = state["messages"][-1].content

    try:
        response = llm.invoke([
            SystemMessage(content=CLASSIFY_SYSTEM_PROMPT),
            *state["messages"],  # full conversation history for context
        ])
        raw_intent = response.content
        state["intent"] = parse_intent(raw_intent)

    except Exception as e:
        logger.error(
            "LLM call failed during intent classification: %s — defaulting to '%s'",
            e,
            FALLBACK_INTENT,
        )
        state["intent"] = FALLBACK_INTENT

    logger.info("Classified intent as: '%s'", state["intent"])
    return state
