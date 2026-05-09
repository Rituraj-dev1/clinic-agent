"""
State definitions and helpers for the Clinic Agent graph.
"""

from typing import TypedDict, List, Optional
from pydantic import BaseModel

# Graph State

class ClinicState(TypedDict):
    messages: List
    intent: str
    patient_name: str
    doctor: str
    appointment_date: str
    reason: str
    confirmed_slot: str  # ISO datetime of booked slot (filled after calendar check)

# Structured Output Model


class BookingDetails(BaseModel):
    name: Optional[str] = None
    doctor: Optional[str] = None
    date: Optional[str] = None
    reason: Optional[str] = None

# Helpers

def create_initial_state() -> ClinicState:
    return ClinicState(
        messages=[],
        intent="",
        patient_name="",
        doctor="",
        appointment_date="",
        reason="",
        confirmed_slot="",
    )


PLACEHOLDER_VALUES = {"null", "none", "n/a", "na", "unknown", "not specified", "not provided"}

def is_missing(value: str) -> bool:

    if not value:
        return True
    v = value.strip().lower()
    return v == "" or v in PLACEHOLDER_VALUES or any(p in v for p in ("not specified", "not provided"))
