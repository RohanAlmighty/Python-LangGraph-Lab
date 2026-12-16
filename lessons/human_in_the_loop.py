"""
Lesson 7: pause the graph for a human decision with ``interrupt()`` and resume it with ``Command(resume=...)``.

- Pause: ``interrupt(payload)`` stops the run, saves a checkpoint, and returns the payload to the caller.
- Resume: ``graph.invoke(Command(resume=answer), config=...)`` restarts the paused node, and
  ``interrupt()`` returns ``answer`` this time.
- Restart rule: the paused node runs again from the top on resume, so code before ``interrupt()``
  must not have side effects.
- Checkpointer: interrupts need one. This lesson uses ``InMemorySaver`` because pause and resume
  happen in the same run.
- Graph: ``draft`` (model writes an answer) -> ``review`` (human approves or replaces it) -> END.
"""

from functools import partial
from typing import Dict, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from config import ChatModel, RunConfig, create_chat_model, load_config

DRAFT_PROMPT: str = "Answer the question in two or three short sentences."
APPROVE_WORDS: set = {"", "approve", "ok", "yes", "y"}
THREAD: Dict[str, object] = {"configurable": {"thread_id": "review-1"}}


class ReviewState(TypedDict):
    """State shared by the nodes in the review graph.

    :param question: User question.
    :param draft: Model's draft answer.
    :param final: Answer after the human decision.
    """

    question: str
    draft: str
    final: str


def draft(state: ReviewState, model: ChatModel) -> Dict[str, object]:
    """Write a draft answer to the question.

    :param state: Current graph state.
    :param model: Chat model that writes the draft.
    :return: Partial update containing ``draft``.
    """
    reply = model.invoke([("system", DRAFT_PROMPT), ("human", state["question"])])
    return {"draft": reply.text}


def review(state: ReviewState) -> Dict[str, object]:
    """Pause for a human decision. Approve the draft, or replace it with typed text.

    :param state: Current graph state.
    :return: Partial update containing ``final``.
    """
    decision = interrupt(
        {
            "draft": state["draft"],
            "instructions": "Press Enter to approve, or type a replacement answer.",
        }
    )
    text = str(decision).strip()
    if text.casefold() in APPROVE_WORDS:
        return {"final": state["draft"]}
    return {"final": text}


def build_graph(
    model: ChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """Add the nodes, connect them in order, and compile with a checkpointer.

    :param model: Chat model used by the ``draft`` node.
    :param checkpointer: Checkpointer required for ``interrupt()``.
    :return: Compiled graph that pauses at ``review``.
    """
    builder = StateGraph(ReviewState)
    builder.add_node("draft", partial(draft, model=model))
    builder.add_node("review", review)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "review")
    builder.add_edge("review", END)
    return builder.compile(checkpointer=checkpointer)


def main() -> None:
    """Draft an answer, pause for a human decision, then resume with the typed decision.

    :return: None.
    """
    config: RunConfig = load_config()
    graph = build_graph(create_chat_model(config), InMemorySaver())

    result = graph.invoke({"question": config.prompt}, config=THREAD)
    pending = result.get("__interrupt__", [])
    if not pending:
        print(f"final: {result['final']}")
        return

    payload = pending[0].value
    print(f"draft: {payload['draft']}")
    decision = input(f"\n{payload['instructions']}\n> ")

    result = graph.invoke(Command(resume=decision), config=THREAD)
    print(f"\nfinal: {result['final']}")


if __name__ == "__main__":
    main()
