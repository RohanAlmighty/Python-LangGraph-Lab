"""
Lesson 6: compare the ``updates``, ``values``, and ``messages`` stream modes.

- ``updates``: after each node, prints only the keys that node changed.
- ``values``: after each step, prints the full state so far.
- ``messages``: prints each token from the model as it arrives, tagged with the node that produced it.
- Graph: ``answer`` (model call) -> ``count_words`` (plain Python) -> END.
"""

from functools import partial
from typing import Annotated, Dict, List, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from config import ChatModel, RunConfig, create_chat_model, load_config

ANSWER_PROMPT: str = "Answer the latest question in two or three short sentences."


class StreamState(TypedDict):
    """State shared by every node in the graph.

    :param messages: Conversation so far. ``add_messages`` appends each new message.
    :param word_count: Number of words in the latest message, set by ``count_words``.
    """

    messages: Annotated[List[AnyMessage], add_messages]
    word_count: int


def answer(state: StreamState, model: ChatModel) -> Dict[str, object]:
    """Reply to the latest question.

    :param state: Current graph state.
    :param model: Chat model that writes the reply.
    :return: Partial update containing the reply message.
    """
    reply = model.invoke([("system", ANSWER_PROMPT), *state["messages"]])
    return {"messages": [reply]}


def count_words(state: StreamState) -> Dict[str, object]:
    """Count the words in the latest message. No model call here.

    :param state: Current graph state.
    :return: Partial update containing ``word_count``.
    """
    return {"word_count": len(state["messages"][-1].text.split())}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Add the nodes, connect them in order, and compile the graph.

    :param model: Chat model used by the ``answer`` node.
    :return: Compiled graph that accepts a ``StreamState`` input.
    """
    builder = StateGraph(StreamState)
    builder.add_node("answer", partial(answer, model=model))
    builder.add_node("count_words", count_words)

    builder.add_edge(START, "answer")
    builder.add_edge("answer", "count_words")
    builder.add_edge("count_words", END)

    return builder.compile()


def run_updates(graph: CompiledStateGraph, prompt: str) -> None:
    """Print the keys each node changed, one line per node.

    :param graph: Compiled graph to run.
    :param prompt: User question.
    :return: None.
    """
    print("=== updates ===")
    for chunk in graph.stream(_input(prompt), stream_mode="updates"):
        for node, update in chunk.items():
            print(f"{node}: changed keys {list(update.keys())}")
    print()


def run_values(graph: CompiledStateGraph, prompt: str) -> None:
    """Print the full state after every step.

    :param graph: Compiled graph to run.
    :param prompt: User question.
    :return: None.
    """
    print("=== values ===")
    for state in graph.stream(_input(prompt), stream_mode="values"):
        print(f"messages={len(state['messages'])}, word_count={state['word_count']}")
    print()


def run_messages(graph: CompiledStateGraph, prompt: str) -> None:
    """Print model tokens as they arrive, grouped by the node that produced them, and count the chunks.

    A count above 1 means the reply arrived in pieces (streamed). A count of 1 means it arrived all at once.

    :param graph: Compiled graph to run.
    :param prompt: User question.
    :return: None.
    """
    print("=== messages ===")
    current_node = None
    chunk_count = 0
    for chunk, metadata in graph.stream(_input(prompt), stream_mode="messages"):
        node = metadata.get("langgraph_node")
        if node != current_node:
            current_node = node
            print(f"\n[{node}] ", end="", flush=True)
        if chunk.text:
            chunk_count += 1
        print(chunk.text, end="", flush=True)
    print(f"\n\nchunks received: {chunk_count}\n")


def _input(prompt: str) -> Dict[str, object]:
    """Build the initial graph input for one run.

    :param prompt: User question.
    :return: Initial state with the question as the first message.
    """
    return {"messages": [HumanMessage(content=prompt)], "word_count": 0}


def main() -> None:
    """Run the same prompt in each stream mode so the output can be compared.

    :return: None.
    """
    config: RunConfig = load_config()
    graph = build_graph(create_chat_model(config))

    run_updates(graph, config.prompt)
    run_values(graph, config.prompt)
    run_messages(graph, config.prompt)


if __name__ == "__main__":
    main()
