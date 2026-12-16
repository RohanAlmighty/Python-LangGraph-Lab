"""
Lesson 4: build a tool-calling loop by hand with ``ToolNode`` and ``tools_condition``.

- State: ``Annotated[List[AnyMessage], add_messages]`` so tool calls and tool results append to history.
- Model node: binds ``get_current_time`` and ``days_until`` to the model and invokes it.
- Conditional edge: ``tools_condition`` routes to ``tools`` if the model asked for a tool, or ``END`` otherwise.
- Loop edge: ``tools`` always routes back to ``call_model`` so the model can read the tool result and answer.
"""

from datetime import date, datetime
from functools import partial
from typing import Annotated, Dict, List, TypedDict
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from config import ChatModel, RunConfig, create_chat_model, load_config

DEFAULT_TIMEZONE: str = "Asia/Kolkata"
RECURSION_LIMIT: int = 10
SYSTEM_PROMPT: str = "You are a helpful assistant. Use a tool when it helps answer the question. Answer briefly."


@tool
def get_current_time(timezone_name: str = DEFAULT_TIMEZONE) -> str:
    """Return the current date and time in an IANA timezone. Defaults to IST (Asia/Kolkata).

    :param timezone_name: IANA timezone name, for example Asia/Kolkata or America/New_York.
    :return: Current date and time in ISO 8601 format, or an error message if the timezone is unknown.
    """
    try:
        zone = ZoneInfo(timezone_name or DEFAULT_TIMEZONE)
    except (ValueError, KeyError):
        return f"Unknown timezone '{timezone_name}'. Use an IANA name such as Asia/Kolkata."
    return datetime.now(zone).isoformat(timespec="seconds")


@tool
def days_until(target_date: str, today: str) -> str:
    """Count the days from today until a target date. Get today's date from get_current_time first.

    :param target_date: Target date in YYYY-MM-DD format, for example 2027-01-26.
    :param today: Today's date or date-time as returned by get_current_time.
    :return: How many days away the target date is, or an error message if an input is invalid.
    """
    try:
        target = date.fromisoformat(target_date.strip())
    except ValueError:
        return f"Invalid target_date '{target_date}'. Use YYYY-MM-DD, for example 2027-01-26."
    try:
        current = datetime.fromisoformat(today.strip()).date()
    except ValueError:
        return f"Invalid today '{today}'. Pass the value returned by get_current_time."

    days = (target - current).days
    if days == 0:
        return f"{target.isoformat()} is today ({current.isoformat()})."
    if days > 0:
        return f"{target.isoformat()} is {days} days from {current.isoformat()}."
    return f"{target.isoformat()} was {-days} days before {current.isoformat()}."


TOOLS: List[BaseTool] = [get_current_time, days_until]


class AgentState(TypedDict):
    """State shared by the model node and the tool node.

    :param messages: Growing list of human, AI, and tool messages.
    """

    messages: Annotated[List[AnyMessage], add_messages]


def call_model(state: AgentState, model_with_tools: object) -> Dict[str, object]:
    """Send the conversation history to the tool-enabled model.

    :param state: Current graph state.
    :param model_with_tools: Chat model bound with ``TOOLS``.
    :return: Partial update containing the model's reply message.
    """
    reply = model_with_tools.invoke([("system", SYSTEM_PROMPT), *state["messages"]])  # type: ignore[attr-defined]
    return {"messages": [reply]}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Wire ``call_model`` and ``ToolNode`` into a tool-calling loop and compile the graph.

    :param model: Chat model to bind tools to.
    :return: Compiled graph that loops until the model stops requesting tools.
    """
    model_with_tools = model.bind_tools(TOOLS)

    builder = StateGraph(AgentState)
    builder.add_node(
        "call_model", partial(call_model, model_with_tools=model_with_tools)
    )
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("tools", "call_model")

    return builder.compile()


def main() -> None:
    """Create the model, run the tool-calling graph, and print each step in the history.

    :return: None.
    """
    config: RunConfig = load_config()

    graph = build_graph(create_chat_model(config))
    final_state = graph.invoke(
        {"messages": [HumanMessage(content=config.prompt)]},
        config={"recursion_limit": RECURSION_LIMIT},
    )

    for message in final_state["messages"]:
        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print(f"tool_call: {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            print(f"tool_result ({message.name}): {message.content}")
        else:
            print(f"{message.type}: {message.text}")


if __name__ == "__main__":
    main()
