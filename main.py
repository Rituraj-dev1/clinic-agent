
import logging
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.types import Command

from config import create_llm, logger
from state import create_initial_state
from graph import create_clinic_graph

# Setup
llm = create_llm()
graph = create_clinic_graph(llm)


def run_conversation():

    state = create_initial_state()
    thread = {"configurable": {"thread_id": "patient_1"}}

    print("\n╔══════════════════════════════════════╗")
    print("║  Sunrise Clinic AI Receptionist      ║")
    print("╚══════════════════════════════════════╝")
    print("Type 'quit' to exit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        state["messages"].append(HumanMessage(content=user_input))

        # what we pass to graph.invoke — normally the state,
        # but Command(resume=...) when resuming from an interrupt
        invoke_input = state

        while True:
            try:
                result = graph.invoke(invoke_input, thread)
            except Exception as e:
                logger.error("Graph invocation failed: %s", e, exc_info=True)
                print(
                    "\nBot: I'm sorry, something went wrong on my end. "
                    "Could you please try again?\n"
                )
                break

            # Handle interrupt (booking loop asking for more info)
            if isinstance(result, dict) and "__interrupt__" in result:

                try:
                    interrupt_obj = result["__interrupt__"][0]
                    print(f"\nBot: {interrupt_obj.value}\n")
                except (IndexError, KeyError, AttributeError) as e:
                    logger.error("Failed to read interrupt value: %s", e)
                    print(
                        "\nBot: I need a bit more information. "
                        "Could you tell me your name, preferred date, "
                        "and reason for your visit?\n"
                    )

                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    return

                if not user_input:
                    continue

                if user_input.lower() == "quit":
                    print("Goodbye!")
                    return

                # Resume the graph from the interrupt — Command tells LangGraph
                # to continue where it paused, passing user_input as the return
                # value of the interrupt() call inside the booking node
                invoke_input = Command(resume=user_input)
                continue

            # Handle normal completion
            if not isinstance(result, dict):
                logger.error(
                    "Graph returned unexpected type %s — expected dict.",
                    type(result).__name__,
                )
                print(
                    "\nBot: I'm sorry, something went wrong. "
                    "Could you please try again?\n"
                )
                break

            # Extract AI messages from the result
            messages = result.get("messages", [])
            ai_messages = [
                m for m in messages if isinstance(m, AIMessage)
            ]

            if ai_messages:
                print(f"\nBot: {ai_messages[-1].content}\n")
            else:
                logger.warning("Graph completed but no AI message was produced.")

            state = result
            # Reset for next turn
            state["intent"] = ""
            state["patient_name"] = ""
            state["doctor"] = ""
            state["appointment_date"] = ""
            state["reason"] = ""
            state["confirmed_slot"] = ""
            break


# Entry Point
if __name__ == "__main__":
    run_conversation()