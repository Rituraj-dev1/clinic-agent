"""
LangGraph construction for the Clinic Agent.

Graph topology:

    classify ──→ extract ──→ booking ──┐
       │                        │      │
       │                        └──────┘  (loop until all required fields filled)
       │                        │
       │                  (all fields ready)
       │                        │
       │                  check_availability
       │                    │         │
       │              (slot found) (no slots → interrupt → back to extract)
       │                    │
       │              confirm_booking ──→ END
       │
       └──→ question ──→ END
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import ClinicState, is_missing
from nodes.classify import classify_intent
from nodes.extract import extract_booking_details
from nodes.booking import handle_booking
from nodes.question import handle_question
from nodes.availability import check_availability
from nodes.confirm import confirm_booking

logger = logging.getLogger("clinic_agent.graph")


def create_clinic_graph(llm):

    graph = StateGraph(ClinicState)

    # Register nodes
    graph.add_node("classify", lambda s: classify_intent(s, llm))
    graph.add_node("extract", lambda s: extract_booking_details(s, llm))
    graph.add_node("booking", lambda s: handle_booking(s, llm))
    graph.add_node("question", lambda s: handle_question(s, llm))
    graph.add_node("check_availability", lambda s: check_availability(s, llm))
    graph.add_node("confirm_booking", lambda s: confirm_booking(s, llm))

    # Entry point
    graph.set_entry_point("classify")

    # After classification: route to extract (booking) or question
    graph.add_conditional_edges(
        "classify",
        lambda s: s["intent"],
        {
            "booking": "extract",
            "question": "question",
        },
    )

    # After extraction: always go to booking check
    graph.add_edge("extract", "booking")

    # After question: end
    graph.add_edge("question", END)

    # After booking: if required fields are filled → check_availability,
    # otherwise loop back to extract for more info
    graph.add_conditional_edges(
        "booking",
        lambda s: (
            "check_availability"
            if not any([
                is_missing(s["patient_name"]),
                is_missing(s["appointment_date"]),
                is_missing(s["reason"]),
            ])
            else "extract"
        ),
        {
            "extract": "extract",
            "check_availability": "check_availability",
        },
    )

    # After check_availability: if a slot was confirmed → confirm_booking,
    # otherwise loop back to extract (date was reset, user provided new date)
    graph.add_conditional_edges(
        "check_availability",
        lambda s: "confirm_booking" if s.get("confirmed_slot") else "extract",
        {
            "confirm_booking": "confirm_booking",
            "extract": "extract",
        },
    )

    # After confirm_booking: end
    graph.add_edge("confirm_booking", END)

    # Compile with checkpointer (required for interrupt/resume)
    checkpointer = MemorySaver()
    compiled = graph.compile(checkpointer=checkpointer)

    logger.info("Clinic graph compiled successfully.")
    return compiled
