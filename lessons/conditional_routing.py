"""
Lesson 2: send each question down one of two branches, chosen by a conditional edge.

- Classify: a model node labels the question as ``factual`` or ``opinion`` and stores the label in state.
- Route: ``add_conditional_edges`` reads the label and picks the next node.
- Branches: each branch answers with its own instructions, so the two replies differ in style.
- Model: the classify and answer nodes call the model, so a provider (Ollama or Groq) must be running.
"""

from functools import partial
from typing import Dict, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import ChatModel, RunConfig, create_chat_model, load_config

FACTUAL: str = "factual"
OPINION: str = "opinion"

CLASSIFY_PROMPT: str = (
    "Decide whether the user's question is 'factual' or 'opinion'. "
    "A factual question has one answer that can be checked. "
    "An opinion question has no single checkable answer: reasonable people disagree, "
    "or the answer depends on values, preferences, or judgment. "
    "Reply with one word: 'factual' or 'opinion'."
)
FACTUAL_PROMPT: str = "Answer the factual question in one short sentence."
OPINION_PROMPT: str = (
    "Take a clear stance by choosing the best side or option, and give a brief justification. "
    "Keep the whole reply under 60 words."
)


class RouteState(TypedDict):
    """State shared by every node in the graph.

    :param question: Raw text typed by the user.
    :param category: Label from the classify node, either ``factual`` or ``opinion``.
    :param answer: Reply from the answer node that ran.
    :param report: Final text produced by the last node.
    """

    question: str
    category: str
    answer: str
    report: str


def ask(model: ChatModel, system_prompt: str, question: str) -> str:
    """Send one instruction and one question to the model and return the reply text.

    :param model: Chat model to call.
    :param system_prompt: Instructions for this step.
    :param question: Question to classify or answer.
    :return: Text of the model's reply.
    """
    reply = model.invoke([("system", system_prompt), ("human", question)])
    return reply.text


def classify(state: RouteState, model: ChatModel) -> Dict[str, object]:
    """Label the question as factual or opinion.

    Small models can add extra text, so the label is read from the last word of the reply.

    :param state: Current graph state.
    :param model: Chat model that classifies the question.
    :return: Partial update containing the ``category`` key.
    """
    reply = ask(model, CLASSIFY_PROMPT, state["question"])
    last_word = (
        reply.strip().split()[-1].strip(".'\"!").casefold() if reply.strip() else ""
    )
    return {"category": OPINION if last_word == OPINION else FACTUAL}


def route_by_category(state: RouteState) -> str:
    """Return the label that picks the next branch.

    :param state: Current graph state.
    :return: ``factual`` or ``opinion``.
    """
    return state["category"]


def answer_factual(state: RouteState, model: ChatModel) -> Dict[str, object]:
    """Answer a factual question briefly.

    :param state: Current graph state.
    :param model: Chat model that writes the answer.
    :return: Partial update containing the ``answer`` key.
    """
    return {"answer": ask(model, FACTUAL_PROMPT, state["question"])}


def answer_opinion(state: RouteState, model: ChatModel) -> Dict[str, object]:
    """Answer an opinion question by choosing the best side and justifying it.

    :param state: Current graph state.
    :param model: Chat model that writes the answer.
    :return: Partial update containing the ``answer`` key.
    """
    return {"answer": ask(model, OPINION_PROMPT, state["question"])}


def write_report(state: RouteState) -> Dict[str, object]:
    """Build a short report from the category and the answer.

    :param state: Current graph state.
    :return: Partial update containing the ``report`` key.
    """
    report = f"Category: {state['category']}\nAnswer: {state['answer']}"
    return {"report": report}


def build_graph(model: ChatModel) -> CompiledStateGraph:
    """Add the nodes, connect the branches, and compile the graph.

    :param model: Chat model passed to the classify and answer nodes.
    :return: Compiled graph that accepts a ``RouteState`` input.
    """
    builder = StateGraph(RouteState)
    builder.add_node("classify", partial(classify, model=model))
    builder.add_node("answer_factual", partial(answer_factual, model=model))
    builder.add_node("answer_opinion", partial(answer_opinion, model=model))
    builder.add_node("write_report", write_report)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_category,
        {FACTUAL: "answer_factual", OPINION: "answer_opinion"},
    )
    builder.add_edge("answer_factual", "write_report")
    builder.add_edge("answer_opinion", "write_report")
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
