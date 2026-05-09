"""
Booking handler node.

Checks for missing fields and uses LangGraph's interrupt() to loop
back to the user until all required information is collected.
"""

import logging
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import interrupt

from state import ClinicState, is_missing

logger = logging.getLogger("clinic_agent.booking")


def handle_booking(state: ClinicState, llm) -> ClinicState:
    """
    Check whether all required booking fields are present.

    If fields are missing:
        → calls interrupt() to yield control back to the user
        → when the user responds, the graph resumes and loops
          back through extract → booking

    If all fields are present:
        → generates a confirmation message and ends.
    """
    required_missing = []
    optional_missing = []

    if is_missing(state["patient_name"]):
        required_missing.append("your name")

    if is_missing(state["appointment_date"]):
        required_missing.append("a preferred date or time")

    if is_missing(state["reason"]):
        required_missing.append("the reason for your visit")

    if is_missing(state["doctor"]):
        optional_missing.append("a preferred doctor")

    if required_missing:
        prompt = f"I still need {', '.join(required_missing)} to complete your booking."
        if optional_missing:
            prompt += f" You can also optionally provide {', '.join(optional_missing)}."

        logger.info("Booking incomplete — missing: %s", ", ".join(required_missing))

        user_input = interrupt(prompt)

        # Resume here after user responds
        state["messages"].append(HumanMessage(content=user_input))
        return state

    # ── All fields collected — build confirmation ──

    date_display = state["appointment_date"] or ""
    # Safe .upper() — protect against None or non-string
    try:
        if date_display.upper() == "ASAP":
            date_display = "the next available slot"
    except AttributeError:
        logger.warning(
            "appointment_date is not a string (%r) — using as-is.",
            date_display,
        )
        date_display = str(date_display)

    doctor_display = state["doctor"] or "Any available doctor"

    confirmation = (
        f"You're booked, {state['patient_name']}. "
        f"{doctor_display} on {date_display} "
        f"for {state['reason']}."
    )

    logger.info("Booking confirmed for %s", state["patient_name"])
    state["messages"].append(AIMessage(content=confirmation))
    return state
