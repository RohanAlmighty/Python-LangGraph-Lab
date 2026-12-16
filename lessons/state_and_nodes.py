"""
Lesson 1: define a state, write nodes that update it, and wire them into a graph.

- State: a ``TypedDict`` that every node reads from and writes to.
- Nodes: plain functions that receive the state and return only the keys they change.
- Edges: connect ``START`` to the first node, each node to the next, and the last node to ``END``.
- Invoke: ``graph.invoke`` runs the nodes in order and returns the final state.
- Model: one node calls the chat model, so a provider (Ollama or Groq) must be running.
"""

from functools import partial
from typing import Dict, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import ChatModel, RunConfig, create_chat_model, load_config

ANSWER_PROMPT: str = "Answer the question in one or two short sentences."


class ReportState(TypedDict):
    """State shared by every node in the graph.

    :param question: Raw text typed by the user.
    :param cleaned: The question with extra whitespace removed.
    :param word_count: Number of words in the cleaned question.
    :param answer: Reply from the chat model.
    :param report: Final text produced by the last node.
    """

    question: str
    cleaned: str
    word_count: int
    answer: str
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


def answer_question(state: ReportState, model: ChatModel) -> Dict[str, object]:
    """Ask the chat model to answer the cleaned question in a short reply.

    :param state: Current graph state.
    :param model: Chat model that writes the answer.
    :return: Partial update containing the ``answer`` key.
    """
    response = model.invoke([("system", ANSWER_PROMPT), ("human", state["cleaned"])])
    return {"answer": response.text}


def write_report(state: ReportState) -> Dict[str, object]:
    """Build a short report from the cleaned question, its word count, and the answer.

    :param state: Current graph state.
    :return: Partial update containing the ``report`` key.
    """
    report = (
        f"Question: {state['cleaned']}\n"
        f"Words: {state['word_count']}\n"
        f"Answer: {state['answer']}"
    )
    return {"report": report}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Add the nodes, connect them in order, and compile the graph.

    :param model: Chat model passed to the answer node.
    :return: Compiled graph that accepts a ``ReportState`` input.
    """
    builder = StateGraph(ReportState)
    builder.add_node("normalize", normalize)
    builder.add_node("count_words", count_words)
    builder.add_node("answer_question", partial(answer_question, model=model))
    builder.add_node("write_report", write_report)

    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "count_words")
    builder.add_edge("count_words", "answer_question")
    builder.add_edge("answer_question", "write_report")
    builder.add_edge("write_report", END)

    return builder.compile()


def main() -> None:
    """Create the model, run the graph on the prompt, and print the report and the final state.

    :return: None.
    """
    config: RunConfig = load_config()

    graph = build_graph(create_chat_model(config))
    final_state = graph.invoke({"question": config.prompt})

    print(final_state["report"])
    print(f"\nFinal state: {final_state}")


if __name__ == "__main__":
    main()
