"""
Lesson 1: define a state, write nodes that update it, and wire them into a graph.

- State: a ``TypedDict`` that every node reads from and writes to.
- Nodes: plain functions that receive the state and return only the keys they change.
- Edges: connect ``START`` to the first node, each node to the next, and the last node to ``END``.
- Invoke: ``graph.invoke`` runs the nodes in order and returns the final state.

No model is called in this lesson, so it runs offline.
"""

from typing import Dict, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import RunConfig, load_config


class ReportState(TypedDict):
    """State shared by every node in the graph.

    :param question: Raw text typed by the user.
    :param cleaned: The question with extra whitespace removed.
    :param word_count: Number of words in the cleaned question.
    :param report: Final text produced by the last node.
    """

    question: str
    cleaned: str
    word_count: int
    report: str


def normalize(state: ReportState) -> Dict[str, object]:
    """Collapse runs of whitespace in the question.

    :param state: Current graph state.
    :return: Partial update containing the ``cleaned`` key.
    """
    return {"cleaned": " ".join(state["question"].split())}


def count_words(state: ReportState) -> Dict[str, object]:
    """Count the words in the cleaned question.

    :param state: Current graph state.
    :return: Partial update containing the ``word_count`` key.
    """
    return {"word_count": len(state["cleaned"].split())}


def write_report(state: ReportState) -> Dict[str, object]:
    """Build a short report from the cleaned question and its word count.

    :param state: Current graph state.
    :return: Partial update containing the ``report`` key.
    """
    report = f"Question: {state['cleaned']}\nWords: {state['word_count']}"
    return {"report": report}


def build_graph() -> CompiledStateGraph:
    """Add the nodes, connect them in order, and compile the graph.

    :return: Compiled graph that accepts a ``ReportState`` input.
    """
    builder = StateGraph(ReportState)
    builder.add_node("normalize", normalize)
    builder.add_node("count_words", count_words)
    builder.add_node("write_report", write_report)

    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "count_words")
    builder.add_edge("count_words", "write_report")
    builder.add_edge("write_report", END)

    return builder.compile()


def main() -> None:
    """Run the graph on the prompt and print the report and the final state.

    :return: None.
    """
    config: RunConfig = load_config()

    graph = build_graph()
    final_state = graph.invoke({"question": config.prompt})

    print(final_state["report"])
    print(f"\nFinal state: {final_state}")


if __name__ == "__main__":
    main()
