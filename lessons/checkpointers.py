"""
Lesson 5: keep memory across turns with ``InMemorySaver`` and ``thread_id``.

- Checkpointer: ``builder.compile(checkpointer=InMemorySaver())`` saves state after every node.
- Thread config: passing ``{"configurable": {"thread_id": "session-1"}}`` loads prior messages
  automatically, so each ``invoke`` only passes the new user message.
- Isolation: a different ``thread_id`` starts with an empty history.
"""

from functools import partial
from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from config import ChatModel, RunConfig, create_chat_model, load_config

SYSTEM_PROMPT: str = "You are a helpful assistant. Answer in one short sentence."
FOLLOW_UP_QUESTION: str = "What did I just tell you in my previous message?"
ISOLATION_QUESTION: str = "Do you know anything about me from earlier?"


class ChatState(TypedDict):
    """State holding the conversation history for one thread.

    :param messages: Growing list of messages, merged with ``add_messages``.
    """

    messages: Annotated[List[AnyMessage], add_messages]


def respond(state: ChatState, model: ChatModel) -> Dict[str, object]:
    """Send the thread's message history to the model and append its reply.

    :param state: Current graph state loaded by the checkpointer.
    :param model: Chat model to invoke.
    :return: Partial update containing the model's reply message.
    """
    reply = model.invoke([("system", SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Compile a single-node chat graph with an in-memory checkpointer.

    :param model: Chat model used by the ``respond`` node.
    :return: Compiled graph that persists state per ``thread_id``.
    """
    builder = StateGraph(ChatState)
    builder.add_node("respond", partial(respond, model=model))
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=InMemorySaver())


def main() -> None:
    """Run two turns on one thread and one turn on a second thread to show persistence and isolation.

    :return: None.
    """
    config: RunConfig = load_config()
    graph = build_graph(create_chat_model(config))

    thread_1 = {"configurable": {"thread_id": "session-1"}}
    thread_2 = {"configurable": {"thread_id": "session-2"}}

    print("=== Thread session-1 (Turn 1) ===")
    print(f"human: {config.prompt}")
    state_1 = graph.invoke(
        {"messages": [HumanMessage(content=config.prompt)]}, config=thread_1
    )
    print(f"ai: {state_1['messages'][-1].text}")

    print("\n=== Thread session-1 (Turn 2 — same thread_id) ===")
    print(f"human: {FOLLOW_UP_QUESTION}")
    state_2 = graph.invoke(
        {"messages": [HumanMessage(content=FOLLOW_UP_QUESTION)]}, config=thread_1
    )
    print(f"ai: {state_2['messages'][-1].text}")

    saved = graph.get_state(thread_1)
    print(f"saved messages in session-1: {len(saved.values['messages'])}")

    print("\n=== Thread session-2 (new thread_id) ===")
    print(f"human: {ISOLATION_QUESTION}")
    state_3 = graph.invoke(
        {"messages": [HumanMessage(content=ISOLATION_QUESTION)]}, config=thread_2
    )
    print(f"ai: {state_3['messages'][-1].text}")


if __name__ == "__main__":
    main()
