"""
Telegram bot frontend for the Sunrise Clinic AI Receptionist.

Run with: python telegram_bot.py

Same graph and logic as main.py (CLI), just different I/O layer.
Each Telegram chat gets its own conversation state and thread.
"""

import logging
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import Command

from config import create_llm, TELEGRAM_BOT_TOKEN, logger
from state import create_initial_state
from graph import create_clinic_graph

# Shared graph instance (thread-safe — LangGraph uses per-thread checkpoints)
llm = create_llm()
graph = create_clinic_graph(llm)

# Per-user conversation state
# {chat_id: {"state": ClinicState, "thread": {...}, "awaiting_interrupt": bool}}
user_sessions = {}


def _get_session(chat_id: int) -> dict:
    """Get or create a session for a Telegram chat."""
    if chat_id not in user_sessions:
        user_sessions[chat_id] = {
            "state": create_initial_state(),
            "thread": {"configurable": {"thread_id": f"telegram_{chat_id}"}},
            "awaiting_interrupt": False,
        }
    return user_sessions[chat_id]


def _reset_booking_fields(state: dict):
    """Reset booking fields after a completed turn."""
    state["intent"] = ""
    state["patient_name"] = ""
    state["doctor"] = ""
    state["appointment_date"] = ""
    state["reason"] = ""
    state["confirmed_slot"] = ""


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    chat_id = update.effective_chat.id
    # Reset session on /start
    user_sessions.pop(chat_id, None)
    session = _get_session(chat_id)

    await update.message.reply_text(
        "👋 Welcome to Sunrise Clinic!\n\n"
        "I'm your AI receptionist. I can help you:\n"
        "📅 Book an appointment\n"
        "❓ Answer questions about our clinic\n\n"
        "How can I help you today?"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle all text messages."""
    chat_id = update.effective_chat.id
    user_text = update.message.text.strip()

    if not user_text:
        return

    session = _get_session(chat_id)
    state = session["state"]
    thread = session["thread"]

    # Decide what to pass to graph.invoke
    if session["awaiting_interrupt"]:
        # User is responding to an interrupt — resume the graph
        invoke_input = Command(resume=user_text)
        session["awaiting_interrupt"] = False
    else:
        # Normal new message
        state["messages"].append(HumanMessage(content=user_text))
        invoke_input = state

    # Run the graph (may loop through multiple interrupts internally,
    # but we handle one interrupt per message in Telegram)
    try:
        result = graph.invoke(invoke_input, thread)
    except Exception as e:
        logger.error("Graph invocation failed for chat %s: %s", chat_id, e, exc_info=True)
        await update.message.reply_text(
            "I'm sorry, something went wrong on my end. Could you please try again?"
        )
        return

    # Handle interrupt
    if isinstance(result, dict) and "__interrupt__" in result:
        try:
            interrupt_obj = result["__interrupt__"][0]
            reply = interrupt_obj.value
        except (IndexError, KeyError, AttributeError) as e:
            logger.error("Failed to read interrupt value: %s", e)
            reply = (
                "I need a bit more information. "
                "Could you tell me your name, preferred date, "
                "and reason for your visit?"
            )

        session["awaiting_interrupt"] = True
        await update.message.reply_text(reply)
        return

    # Handle normal completion
    if not isinstance(result, dict):
        logger.error(
            "Graph returned unexpected type %s for chat %s",
            type(result).__name__, chat_id,
        )
        await update.message.reply_text(
            "I'm sorry, something went wrong. Could you please try again?"
        )
        return

    # Extract the last AI message
    messages = result.get("messages", [])
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]

    if ai_messages:
        await update.message.reply_text(ai_messages[-1].content)
    else:
        logger.warning("Graph completed but no AI message for chat %s", chat_id)

    # Update state and reset for next turn
    session["state"] = result
    _reset_booking_fields(session["state"])


def main():
    if not TELEGRAM_BOT_TOKEN:
        print("ERROR: TELEGRAM_BOT_TOKEN not set in .env")
        return

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Telegram bot starting...")
    print("🤖 Sunrise Clinic bot is running on Telegram!")
    print("Press Ctrl+C to stop.\n")

    app.run_polling()


if __name__ == "__main__":
    main()
