"""
Lesson modules, one per LangGraph topic. Run each with `python -m lessons.<name>`.

To add a lesson, add its name and module path to LESSONS. Modules are imported only when
they run, so `python -m lessons.<name>` does not load the same file twice.
"""

from typing import Dict

LESSONS: Dict[str, str] = {
    "state_and_nodes": "lessons.state_and_nodes",
    "conditional_routing": "lessons.conditional_routing",
    "reducers_and_messages": "lessons.reducers_and_messages",
    "tool_loop": "lessons.tool_loop",
    "checkpointers": "lessons.checkpointers",
    "streaming": "lessons.streaming",
    "human_in_the_loop": "lessons.human_in_the_loop",
    "interactive_graph": "lessons.interactive_graph",
}

DEFAULT_LESSON: str = "interactive_graph"
