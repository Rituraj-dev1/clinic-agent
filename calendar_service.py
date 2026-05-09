import os
import logging
from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

from google.oauth2 import service_account
from googleapiclient.discovery import build

from config import DOCTOR_SCHEDULES, DOCTOR_COLORS, DOCTOR_KEYWORDS

logger = logging.getLogger("clinic_agent.calendar")

SCOPES = ["https://www.googleapis.com/auth/calendar"]

_service = None


def _get_service():
    """Lazy-load the Google Calendar API service."""
    global _service
    if _service is not None:
        return _service

    creds_file = os.getenv("GOOGLE_CREDENTIALS_FILE", "credentials.json")
    try:
        creds = service_account.Credentials.from_service_account_file(
            creds_file, scopes=SCOPES
        )
        _service = build("calendar", "v3", credentials=creds)
        logger.info("Google Calendar API service initialized.")
        return _service
    except Exception as e:
        logger.error("Failed to initialize Google Calendar service: %s", e)
        return None


def resolve_doctor(name: str) -> str:
    """
    Normalize a doctor reference to a canonical name.
    Handles: "Dr. Sharma", "priya", "female doctor", "paediatrician", etc.
    Returns the canonical lowercase name or empty string if unresolved.
    """
    if not name:
        return ""

    name_lower = name.strip().lower()

    # Direct match against known doctor names
    for canonical in DOCTOR_SCHEDULES:
        if canonical in name_lower or name_lower in canonical:
            return canonical

    # Keyword matching from config
    words = set(name_lower.split())
    for canonical, keywords in DOCTOR_KEYWORDS.items():
        if words & keywords:
            return canonical

    return ""


def get_doctor_schedule(doctor: str, target_date: datetime):
    """
    Check if a doctor works on the given date.
    Returns (start_time, end_time) as datetime objects, or None if not available.
    """
    schedule = DOCTOR_SCHEDULES.get(doctor)
    if not schedule:
        return None

    if target_date.weekday() not in schedule["days"]:
        return None

    tz = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
    start_dt = datetime.combine(target_date.date(), schedule["start"], tzinfo=tz)
    end_dt = datetime.combine(target_date.date(), schedule["end"], tzinfo=tz)
    return (start_dt, end_dt)


def get_free_slots(calendar_id: str, doctor: str, target_date: datetime, slot_minutes: int = 30):
    """
    Query Google Calendar for free slots on a given date within the doctor's working hours.

    Returns a list of (start, end) datetime tuples for available slots.
    """
    service = _get_service()
    if service is None:
        logger.error("Calendar service not available.")
        return []

    schedule = get_doctor_schedule(doctor, target_date)
    if schedule is None:
        return []  # Doctor doesn't work this day

    work_start, work_end = schedule

    # Query freebusy
    body = {
        "timeMin": work_start.isoformat(),
        "timeMax": work_end.isoformat(),
        "items": [{"id": calendar_id}],
    }

    try:
        result = service.freebusy().query(body=body).execute()
        busy_blocks = result["calendars"][calendar_id]["busy"]
    except Exception as e:
        logger.error("Freebusy query failed: %s", e)
        return []

    # Parse busy blocks
    tz = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
    busy = []
    for block in busy_blocks:
        busy_start = datetime.fromisoformat(block["start"]).astimezone(tz)
        busy_end = datetime.fromisoformat(block["end"]).astimezone(tz)
        busy.append((busy_start, busy_end))

    # Generate slots and filter out busy ones
    slots = []
    slot_duration = timedelta(minutes=slot_minutes)
    current = work_start

    while current + slot_duration <= work_end:
        slot_end = current + slot_duration
        # Check if this slot overlaps with any busy block
        is_free = True
        for busy_start, busy_end in busy:
            if current < busy_end and slot_end > busy_start:
                is_free = False
                break

        if is_free:
            slots.append((current, slot_end))

        current += slot_duration

    logger.info(
        "Found %d free slots for %s on %s",
        len(slots), doctor, target_date.strftime("%Y-%m-%d"),
    )
    return slots

def find_next_available(calendar_id: str, doctor: str, days_ahead: int = 14, slot_minutes: int = 30):
    """
    Find the next available slot for a doctor within the next N days.
    Used when the patient says "ASAP" or "as soon as possible".
    """
    tz = ZoneInfo(os.getenv("TIMEZONE", "Asia/Kolkata"))
    today = datetime.now(tz)

    for day_offset in range(days_ahead):
        target = today + timedelta(days=day_offset)
        slots = get_free_slots(calendar_id, doctor, target, slot_minutes)
        if slots:
            # Filter out past slots if checking today
            if day_offset == 0:
                slots = [(s, e) for s, e in slots if s > today]
            if slots:
                return slots[0]

    return None


def create_appointment(
    calendar_id: str,
    doctor: str,
    patient_name: str,
    start_time: datetime,
    end_time: datetime,
    reason: str,
):
    """
    Create an appointment event on the Google Calendar.
    Returns the created event or None on failure.
    """
    service = _get_service()
    if service is None:
        logger.error("Calendar service not available.")
        return None

    color_id = DOCTOR_COLORS.get(doctor, "1")
    doctor_display = doctor.title() if doctor else "Any Available Doctor"

    event = {
        "summary": f"Appointment: {patient_name}",
        "description": (
            f"Patient: {patient_name}\n"
            f"Doctor: {doctor_display}\n"
            f"Reason: {reason}"
        ),
        "start": {
            "dateTime": start_time.isoformat(),
            "timeZone": os.getenv("TIMEZONE", "Asia/Kolkata"),
        },
        "end": {
            "dateTime": end_time.isoformat(),
            "timeZone": os.getenv("TIMEZONE", "Asia/Kolkata"),
        },
        "colorId": color_id,
    }

    try:
        created = service.events().insert(
            calendarId=calendar_id, body=event
        ).execute()
        logger.info(
            "Created calendar event '%s' for %s on %s",
            created.get("id"), patient_name, start_time.strftime("%Y-%m-%d %H:%M"),
        )
        return created
    except Exception as e:
        logger.error("Failed to create calendar event: %s", e)
        return None
