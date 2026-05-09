import json
import logging
from langchain_core.messages import HumanMessage, SystemMessage

from state import ClinicState, BookingDetails

logger = logging.getLogger("clinic_agent.extract")

EXTRACT_SYSTEM_PROMPT = """\
Extract booking details from the user's LATEST message ONLY.

Fields: name, doctor, date, reason

CRITICAL RULES:
- ONLY extract info the user EXPLICITLY wrote in this message
- If a field is NOT mentioned at all, return null — do NOT guess or infer
- "please help me book" with no date mentioned → date is null
- "I want to see a doctor" with no name mentioned → name is null  
- Normalize date ONLY if user actually states one:
  "asap" / "earliest" / "whenever" → "ASAP"
  "tomorrow" → "tomorrow"
- If the user only says they want to book without specifics, ALL fields should be null
"""

# Fallback prompt when structured output (function calling) fails
FALLBACK_EXTRACT_PROMPT = """\
Extract booking details from the user's message as JSON.
Return ONLY a JSON object with these keys: name, doctor, date, reason.
CRITICAL: Use null for any field the user did NOT explicitly mention. Do NOT guess.

Examples:
User: "I'm Rahul, headache" → {"name": "Rahul", "doctor": null, "date": null, "reason": "headache"}
User: "please help me book" → {"name": null, "doctor": null, "date": null, "reason": null}
User: "asap, Dr Sharma" → {"name": null, "doctor": "Dr Sharma", "date": "ASAP", "reason": null}
"""


_LLM_NULL_STRINGS = {
    "null", "none", "n/a", "na", "unknown",
    "not specified", "not provided", "not mentioned",
    "tbd", "to be determined", "to be decided",
    "any", "any available", "no preference",
}

def _safe_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in _LLM_NULL_STRINGS:
            return ""
        return stripped
    logger.warning(
        "Expected string for booking field, got %s: %r — converting to str",
        type(value).__name__,
        value,
    )
    return str(value).strip()


def _fallback_extract(llm, user_msg: str) -> BookingDetails:
    """
    Fallback extraction using plain text LLM call + manual JSON parsing.
    Used when structured output (function calling) fails.
    """
    response = llm.invoke([
        SystemMessage(content=FALLBACK_EXTRACT_PROMPT),
        HumanMessage(content=user_msg),
    ])

    raw = response.content.strip()

    # Try to find JSON in the response (might have extra text around it)
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in fallback response: {raw!r}")

    data = json.loads(raw[start:end])
    return BookingDetails(
        name=data.get("name"),
        doctor=data.get("doctor"),
        date=data.get("date"),
        reason=data.get("reason"),
    )


def _apply_extraction(state: ClinicState, details: BookingDetails) -> ClinicState:
    """Apply extracted fields to state, skipping null/empty values."""
    name = _safe_str(details.name)
    if name:
        state["patient_name"] = name

    doctor = _safe_str(details.doctor)
    if doctor:
        state["doctor"] = doctor

    date = _safe_str(details.date)
    if date:
        state["appointment_date"] = date

    reason = _safe_str(details.reason)
    if reason:
        state["reason"] = reason

    return state


def extract_booking_details(state: ClinicState, llm) -> ClinicState:
    # Find the last user message
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    if not last_user_msg.strip():
        logger.warning("No user message found for extraction — skipping.")
        return state

    # Attempt 1: Structured output (function calling)
    try:
        structured_llm = llm.with_structured_output(BookingDetails)
        response = structured_llm.invoke([
            SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
            HumanMessage(content=last_user_msg),
        ])

        if isinstance(response, BookingDetails):
            logger.info("Structured extraction succeeded.")
            return _apply_extraction(state, response)

    except Exception as e:
        logger.warning("Structured extraction failed: %s — trying fallback.", e)

    # Attempt 2: Fallback plain-text extraction
    try:
        details = _fallback_extract(llm, last_user_msg)
        logger.info("Fallback extraction succeeded.")
        return _apply_extraction(state, details)

    except Exception as e:
        logger.error("Fallback extraction also failed: %s — state unchanged.", e)

    return state

