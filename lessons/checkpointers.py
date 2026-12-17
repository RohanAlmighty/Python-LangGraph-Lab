"""
Lesson 5: persist memory across process restarts with ``SqliteSaver`` and ``thread_id``.

- Checkpointer: ``builder.compile(checkpointer=checkpointer)`` saves state after every node
  into a local SQLite database (``checkpoint_db_path()``, in the project's ``data/`` folder).
- Thread config: passing ``{"configurable": {"thread_id": "session-1"}}`` loads prior messages
  from disk, so running the script a second time resumes the same conversation.
- State inspection: ``graph.get_state(thread)`` reads back the saved message history.
"""

from functools import partial
from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from config import (
    ChatModel,
    RunConfig,
    checkpoint_db_path,
    create_chat_model,
    load_config,
)

SYSTEM_PROMPT: str = "You are a helpful assistant. Answer in one short sentence."
THREAD_ID: str = "session-1"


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


def build_graph(
    model: ChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """Compile a single-node chat graph with the given checkpointer.

    :param model: Chat model used by the ``respond`` node.
    :param checkpointer: Checkpointer that persists state per ``thread_id``.
    :return: Compiled graph that saves and reloads state across runs.
    """
    builder = StateGraph(ChatState)
    builder.add_node("respond", partial(respond, model=model))
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=checkpointer)


def main() -> None:
    """Run one turn on ``session-1`` backed by SQLite so re-running resumes the conversation.

    :return: None.
    """
    config: RunConfig = load_config()
    model = create_chat_model(config)
    thread = {"configurable": {"thread_id": THREAD_ID}}

    with SqliteSaver.from_conn_string(str(checkpoint_db_path())) as checkpointer:
        graph = build_graph(model, checkpointer)
        state = graph.invoke(
            {"messages": [HumanMessage(content=config.prompt)]}, config=thread
        )
        saved = graph.get_state(thread)

    print(f"ai: {state['messages'][-1].text}")
    print(
        f"saved messages in {THREAD_ID} ({checkpoint_db_path()}): {len(saved.values['messages'])}"
    )


if __name__ == "__main__":
    main()
