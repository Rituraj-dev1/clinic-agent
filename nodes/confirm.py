import os
import logging
from datetime import datetime

from langchain_core.messages import AIMessage

from state import ClinicState
from calendar_service import create_appointment, resolve_doctor

logger = logging.getLogger("clinic_agent.confirm")


def confirm_booking(state: ClinicState, llm) -> ClinicState:
    """
    Create the actual Google Calendar event and generate a confirmation message.
    """
    calendar_id = os.getenv("CLINIC_CALENDAR_ID", "")
    slot_minutes = int(os.getenv("APPOINTMENT_DURATION_MINUTES", "30"))

    confirmed_slot = state.get("confirmed_slot", "")

    if not confirmed_slot or confirmed_slot == "UNAVAILABLE":
        state["messages"].append(AIMessage(
            content="I'm sorry, I wasn't able to complete your booking. "
                    "Please call us at 022-12345678 for assistance."
        ))
        return state

    # Parse the confirmed slot
    try:
        from datetime import timedelta
        start_time = datetime.fromisoformat(confirmed_slot)
        end_time = start_time + timedelta(minutes=slot_minutes)
    except (ValueError, TypeError) as e:
        logger.error("Failed to parse confirmed slot '%s': %s", confirmed_slot, e)
        state["messages"].append(AIMessage(
            content="Something went wrong with your booking time. "
                    "Please call us at 022-12345678."
        ))
        return state

    doctor = resolve_doctor(state.get("doctor", ""))
    doctor_display = doctor.title() if doctor else "Any available doctor"
    patient_name = state.get("patient_name", "Patient")
    reason = state.get("reason", "General consultation")

    # Create the calendar event
    event = create_appointment(
        calendar_id=calendar_id,
        doctor=doctor,
        patient_name=patient_name,
        start_time=start_time,
        end_time=end_time,
        reason=reason,
    )

    if event:
        day_str = start_time.strftime("%A, %B %d")
        time_str = start_time.strftime("%I:%M %p")
        end_time_str = end_time.strftime("%I:%M %p")

        confirmation = (
            f"You're all booked, {patient_name}! Here are your appointment details:\n\n"
            f"📅 Date: {day_str}\n"
            f"🕐 Time: {time_str} – {end_time_str}\n"
            f"👨‍⚕️ Doctor: {doctor_display}\n"
            f"📋 Reason: {reason}\n\n"
            f"Please arrive 10 minutes early. "
            f"If you need to cancel, please do so at least 2 hours in advance."
        )
        logger.info("Booking confirmed for %s with %s", patient_name, doctor_display)
    else:
        confirmation = (
            f"I found a slot for you, {patient_name}, but had trouble "
            f"saving it to our system. Please call 022-12345678 to confirm "
            f"your appointment with {doctor_display} on {start_time.strftime('%A, %B %d')} "
            f"at {start_time.strftime('%I:%M %p')}."
        )
        logger.error("Calendar event creation failed for %s", patient_name)

    state["messages"].append(AIMessage(content=confirmation))
    return state
