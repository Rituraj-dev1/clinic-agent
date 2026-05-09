import os
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import interrupt

from state import ClinicState, is_missing
from calendar_service import (
    resolve_doctor,
    get_free_slots,
    find_next_available,
)
from config import DOCTOR_SCHEDULES

logger = logging.getLogger("clinic_agent.availability")


def _parse_date(date_str: str) -> list[datetime]:

    tz = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
    today = datetime.now(tz)
    date_lower = date_str.strip().lower()

    if date_lower in ("asap", "earliest", "whenever", "any", "any time", "anytime"):
        # Check next 14 days
        return [today + timedelta(days=i) for i in range(14)]

    if date_lower == "today":
        return [today]

    if date_lower == "tomorrow":
        return [today + timedelta(days=1)]

    # Try parsing common formats
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%B %d", "%b %d", "%d %B", "%d %b"):
        try:
            parsed = datetime.strptime(date_lower, fmt)
            # If no year in format, assume current year
            if parsed.year == 1900:
                parsed = parsed.replace(year=today.year)
            return [parsed.replace(tzinfo=tz)]
        except ValueError:
            continue

    # Day names: "monday", "next wednesday", etc.
    day_names = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for i, day_name in enumerate(day_names):
        if day_name in date_lower:
            days_ahead = (i - today.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7  # Next week if today is that day
            return [today + timedelta(days=days_ahead)]

    # Fallback: treat as ASAP
    logger.warning("Could not parse date '%s' — treating as ASAP.", date_str)
    return [today + timedelta(days=i) for i in range(14)]


def check_availability(state: ClinicState, llm) -> ClinicState:
    """
    Check Google Calendar for available slots based on the booking details.
    If slots are found, store the first one in state.
    If no slots, interrupt and ask the user for alternatives.
    """
    calendar_id = os.getenv("CLINIC_CALENDAR_ID", "")
    slot_minutes = int(os.getenv("APPOINTMENT_DURATION_MINUTES", "30"))

    if not calendar_id:
        logger.error("CLINIC_CALENDAR_ID not set — cannot check availability.")
        state["confirmed_slot"] = "UNAVAILABLE"
        state["messages"].append(AIMessage(
            content="I'm sorry, our booking system is currently unavailable. "
                    "Please call us at 022-12345678 to book your appointment."
        ))
        return state

    # Resolve doctor
    doctor = resolve_doctor(state.get("doctor", ""))

    # If no specific doctor, try both
    doctors_to_check = [doctor] if doctor else list(DOCTOR_SCHEDULES.keys())

    # Parse the requested date(s)
    dates_to_check = _parse_date(state.get("appointment_date", "ASAP"))

    # Search for the first available slot
    for doc in doctors_to_check:
        for target_date in dates_to_check:
            slots = get_free_slots(calendar_id, doc, target_date, slot_minutes)

            # Filter past slots if checking today
            tz = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
            now = datetime.now(tz)
            slots = [(s, e) for s, e in slots if s > now]

            if slots:
                slot_start, slot_end = slots[0]
                state["confirmed_slot"] = slot_start.isoformat()
                state["doctor"] = doc  # Lock in the resolved doctor
                logger.info(
                    "Found slot: %s with %s on %s",
                    slot_start.strftime("%H:%M"),
                    doc.title(),
                    slot_start.strftime("%A, %B %d"),
                )
                return state

    # No slots found — ask the user for alternatives
    if doctor:
        doc_display = doctor.title()
        # Find the doctor's working days
        schedule = DOCTOR_SCHEDULES.get(doctor, {})
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        work_days = ", ".join(day_names[d] for d in sorted(schedule.get("days", [])))
        msg = (
            f"I'm sorry, {doc_display} doesn't have any available slots "
            f"for the dates you requested. {doc_display} is available on {work_days}. "
            f"Would you like to try a different date, or see another doctor?"
        )
    else:
        msg = (
            "I'm sorry, none of our doctors have available slots for the dates you requested. "
            "Would you like to try a different date?"
        )

    logger.info("No available slots found — asking user for alternatives.")
    user_input = interrupt(msg)
    state["messages"].append(HumanMessage(content=user_input))
    # Reset date so extract can pick up the new one
    state["appointment_date"] = ""
    return state
