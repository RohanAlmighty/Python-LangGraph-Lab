"""
Lesson modules, one per LangGraph topic. Run each with `python -m lessons.<name>`.

To add a lesson, add its name and module path to LESSONS. Modules are imported only when
they run, so `python -m lessons.<name>` does not load the same file twice.
"""

from typing import Dict

LESSONS: Dict[str, str] = {
    "state_and_nodes": "lessons.state_and_nodes",
    "conditional_routing": "lessons.conditional_routing",
}

DEFAULT_LESSON: str = "conditional_routing"
