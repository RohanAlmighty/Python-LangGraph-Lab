"""
Lesson 8: combine tools, memory, streaming, and approval interrupts in one interactive chat graph.

- Memory: ``SqliteSaver`` keeps the conversation for one ``thread_id`` across runs (lesson 5).
- Tools: the model can call ``get_current_time`` and ``days_until`` (lesson 4).
- Approval: before any tool runs, ``interrupt()`` shows the requested calls and waits for ``y`` or no (lesson 7).
- Streaming: each node's update prints as soon as the node finishes (lesson 6).
- Graph: ``agent`` -> ``approve`` (only if a tool was requested) -> ``tools`` -> ``agent``.
  A denied call goes back to ``agent`` with a message saying it was denied.
"""

from functools import partial
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from config import (
    ChatModel,
    RunConfig,
    checkpoint_db_path,
    create_chat_model,
    load_config,
)
from lessons.tool_loop import TOOLS

THREAD: Dict[str, object] = {"configurable": {"thread_id": "interactive-1"}}
SYSTEM_PROMPT: str = "You are a helpful assistant. Use a tool when it helps answer the question. Answer briefly."
DENIED_TEXT: str = "The user did not allow this tool call."
APPROVE_WORDS: set = {"y", "yes"}


class ChatState(TypedDict):
    """State for one conversation thread.

    :param messages: Growing list of messages, merged with ``add_messages``.
    """

    messages: Annotated[List[AnyMessage], add_messages]


def agent(state: ChatState, model_with_tools: Any) -> Dict[str, object]:
    """Ask the model for a reply or a tool call.

    :param state: Current graph state.
    :param model_with_tools: Chat model bound with ``TOOLS``.
    :return: Partial update containing the model's reply.
    """
    reply = model_with_tools.invoke([("system", SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def approve(state: ChatState) -> Dict[str, object]:
    """Pause until the user allows the requested tool calls. Deny them if the user says no.

    Nothing runs before ``interrupt()``, so the restart-on-resume rule is safe here.

    :param state: Current graph state. The last message is the model's tool request.
    :return: Empty update if allowed, or denial messages if not.
    """
    last = state["messages"][-1]
    calls: List[Dict[str, object]] = [
        {"name": c["name"], "args": c["args"]} for c in last.tool_calls
    ]
    answer = interrupt(
        {
            "tool_calls": calls,
            "instructions": "Type y to allow these calls, or anything else to deny.",
        }
    )
    if str(answer).strip().casefold() in APPROVE_WORDS:
        return {}
    denials = [
        ToolMessage(content=DENIED_TEXT, tool_call_id=c["id"], name=c["name"])
        for c in last.tool_calls
    ]
    return {"messages": denials}


def route_after_approval(state: ChatState) -> str:
    """Run the tools if they were allowed, or return to the model if they were denied.

    :param state: Current graph state.
    :return: ``"tools"`` or ``"agent"``.
    """
    return "agent" if isinstance(state["messages"][-1], ToolMessage) else "tools"


def build_graph(
    model: ChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """Add the nodes and edges, then compile with a checkpointer.

    :param model: Chat model that decides when to call tools.
    :param checkpointer: Checkpointer that stores each thread's conversation.
    :return: Compiled graph that pauses before running any tool.
    """
    builder = StateGraph(ChatState)
    builder.add_node("agent", partial(agent, model_with_tools=model.bind_tools(TOOLS)))
    builder.add_node("approve", approve)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", tools_condition, {"tools": "approve", END: END}
    )
    builder.add_conditional_edges(
        "approve", route_after_approval, {"tools": "tools", "agent": "agent"}
    )
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


def stream_turn(graph: CompiledStateGraph, inputs: Any) -> None:
    """Run the graph once and print each node's update as it finishes.

    :param graph: Compiled graph to run.
    :param inputs: New user message, or ``Command(resume=...)`` after an approval prompt.
    :return: None.
    """
    for chunk in graph.stream(inputs, config=THREAD, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                continue
            for message in (update or {}).get("messages", []):
                if isinstance(message, ToolMessage):
                    print(f"  tool result ({message.name}): {message.content}")
                elif isinstance(message, AIMessage) and message.tool_calls:
                    for call in message.tool_calls:
                        print(f"  model wants: {call['name']}({call['args']})")
                elif isinstance(message, AIMessage) and message.text:
                    print(f"\nAI: {message.text}")


def pending_approval(graph: CompiledStateGraph) -> Optional[Dict[str, object]]:
    """Return the payload of a paused approval, or None if the thread is not waiting.

    :param graph: Compiled graph to inspect.
    :return: Interrupt payload with ``tool_calls`` and ``instructions``, or None.
    """
    for task in graph.get_state(THREAD).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def main() -> None:
    """Chat in a loop. Tool calls wait for approval, and the conversation is saved in SQLite.

    :return: None.
    """
    config: RunConfig = load_config()
    question: str = config.prompt

    with SqliteSaver.from_conn_string(str(checkpoint_db_path())) as checkpointer:
        graph = build_graph(create_chat_model(config), checkpointer)
        while True:
            stream_turn(graph, {"messages": [HumanMessage(content=question)]})
            while (request := pending_approval(graph)) is not None:
                answer = input(
                    f"\nApproval needed: {request['tool_calls']}\n{request['instructions']}\n> "
                )
                stream_turn(graph, Command(resume=answer))
            follow_up: str = input("\nYou (Enter to exit): ").strip()
            if not follow_up or follow_up.casefold() in {"exit", "quit"}:
                break
            question = follow_up


if __name__ == "__main__":
    main()
