"""
Lesson 3: keep a growing list of messages with a reducer.

- Reducer: ``Annotated[List[AnyMessage], add_messages]`` tells LangGraph how to merge a node's update.
  Without a reducer, the new value replaces the old one.
- Messages: each node returns only its new message, and ``add_messages`` appends it to the list.
- Two model nodes: the second one reads the first reply, so the history grows from node to node.
- Model: both nodes call the chat model, so a provider (Ollama or Groq) must be running.
"""

from functools import partial
from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from config import ChatModel, RunConfig, create_chat_model, load_config

ANSWER_PROMPT: str = (
    "Answer the latest question in the conversation in one or two short sentences."
)
SUMMARY_PROMPT: str = "Write a one-sentence summary of the conversation so far."


class ChatState(TypedDict):
    """State shared by every node in the graph.

    :param messages: Conversation so far. ``add_messages`` appends each new message instead of replacing the list.
    """

    messages: Annotated[List[AnyMessage], add_messages]


def answer(state: ChatState, model: ChatModel) -> Dict[str, object]:
    """Reply to the latest question using the conversation so far.

    :param state: Current graph state.
    :param model: Chat model that writes the reply.
    :return: Partial update containing a new ``messages`` entry.
    """
    reply = model.invoke([("system", ANSWER_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def summarize(state: ChatState, model: ChatModel) -> Dict[str, object]:
    """Add a one-sentence summary of the conversation, including the reply from ``answer``.

    :param state: Current graph state.
    :param model: Chat model that writes the summary.
    :return: Partial update containing a new ``messages`` entry.
    """
    summary = model.invoke(
        [
            ("system", SUMMARY_PROMPT),
            *state["messages"],
            ("human", "Summarize the conversation above in one sentence."),
        ]
    )
    return {"messages": [summary]}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Add the nodes, connect them in order, and compile the graph.

    :param model: Chat model passed to both model nodes.
    :return: Compiled graph that accepts a ``ChatState`` input.
    """
    builder = StateGraph(ChatState)
    builder.add_node("answer", partial(answer, model=model))
    builder.add_node("summarize", partial(summarize, model=model))

    builder.add_edge(START, "answer")
    builder.add_edge("answer", "summarize")
    builder.add_edge("summarize", END)

    return builder.compile()


def main() -> None:
    """Create the model, run the graph on the prompt, and print every message in the history.

    :return: None.
    """
    config: RunConfig = load_config()

    graph = build_graph(create_chat_model(config))
    final_state = graph.invoke({"messages": [HumanMessage(content=config.prompt)]})

    for message in final_state["messages"]:
        print(f"{message.type}: {message.text}")
    print(f"\nMessages in history: {len(final_state['messages'])}")


if __name__ == "__main__":
    main()
