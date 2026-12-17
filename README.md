<div align="center">

# Python-LangGraph-Lab

[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/) [![Python](https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

A hands-on repository for learning LangGraph from scratch.

</div>

Each LangGraph topic has its own file in `lessons/`. Shared setup (CLI parsing and provider configuration) lives in `config.py` and `providers.json`, so the lesson files only contain LangGraph code.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured providers:
  - **Ollama** running locally at `http://localhost:11434/v1`, with `qwen3:4b` (`qwen4b`, default), `qwen3:8b` (`qwen8b`), and `phi4-mini` (`phi4mini`)
  - **Groq** with a `GROQ_API_KEY` environment variable (`openai/gpt-oss-20b` default)
  - **Gemini** with a `GEMINI_API_KEY` environment variable (`gemini-3.5-flash-lite` default)

## Getting Started

Install dependencies:

```bash
uv sync
```

Run a lesson by passing its module name to `python -m`. Each lesson takes the same optional prompt as an argument:

```bash
uv run python -m lessons.state_and_nodes "What is a LangGraph state?"
```

Or run the latest lesson (`conditional_routing`) through the entry point, or pick any lesson with `--lesson`:

```bash
uv run python main.py "Should I learn Rust?"
uv run python main.py --lesson state_and_nodes "What is Apple?"
```

Or run interactively (you will be prompted to type a question):

```bash
uv run python main.py
```

## Configuration

Put your settings in a `.env` file at the project root. `config.py` loads it automatically with `python-dotenv`, so it works from any terminal. Values already set in the shell take priority over `.env`.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama`, `groq`, or `gemini`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `--provider groq` or `LLM_PROVIDER=groq`.
- `GEMINI_API_KEY`: Required only when using `--provider gemini` or `LLM_PROVIDER=gemini`.

### CLI Options

| Flag | Description |
| --- | --- |
| `--lesson` | Lesson to run via `main.py` (defaults to the latest lesson, `interactive_graph`). |
| `prompt` | Positional prompt text. Omit to enter interactively. |
| `--provider` | Provider key from `providers.json` (`ollama`, `groq`, or `gemini`). |
| `--model` | Model alias from `providers.json` (e.g. `qwen4b`, `qwen8b`) or full model name. |
| `--reasoning-effort` | Override the provider's reasoning effort (e.g. `low`, `medium`, `high`). |
| `--temperature` | Sampling temperature (`0` is most deterministic). Applies to every lesson except Gemini, which ignores it (a note is printed). |
| `--max-tokens` | Maximum number of tokens in the reply. Applies to every lesson that calls a model. |

## Project Structure

- `lessons/`: One file per LangGraph topic. Read and edit these while learning. New lessons are registered in `lessons/__init__.py`.
  - `state_and_nodes.py`: Define a `TypedDict` state, write nodes that return partial updates, and wire them with `START`, edges, and `END`. One node calls the chat model to answer the question.
  - `conditional_routing.py`: A model node labels the question as `factual` or `opinion`, and `add_conditional_edges` sends it to one of two answer nodes.
  - `reducers_and_messages.py`: Keep a growing message history with `Annotated[..., add_messages]`. Two model nodes each add a reply, and the reducer appends them instead of overwriting.
  - `tool_loop.py`: Build a tool-calling loop by hand with `ToolNode`, `tools_condition`, and a cycle back to the model node.
  - `checkpointers.py`: Persist memory across process restarts with `SqliteSaver` and `thread_id`, and inspect saved state with `get_state`.
  - `streaming.py`: Compare `updates`, `values`, and `messages` stream modes on the same graph run.
  - `human_in_the_loop.py`: Pause a graph with `interrupt()`, get a human decision, and resume with `Command(resume=...)`.
  - `interactive_graph.py`: Chat loop that combines tools, SQLite memory, streaming, and approval interrupts before each tool call.
- `main.py`: Entry point that runs the latest lesson by default, or any lesson via `--lesson`.
- `config.py`: CLI argument parsing, environment variable lookup, provider config loading, and `create_chat_model`. Gemini uses `ChatGoogleGenerativeAI` (`langchain-google-genai`) so tool calls keep Gemini's `thought_signature`; other providers use `ChatOpenAI`.
- `providers.json`: Provider endpoints, default models, and reasoning settings.
- `.env.example`: Template for the local `.env` file.

## Learning Progress

Each lesson builds on the one before it. Items are checked off after they are tested live.

- [x] **State and nodes**: [`lessons/state_and_nodes.py`](lessons/state_and_nodes.py). Define a `TypedDict` state, write nodes that return partial updates, connect them in a `StateGraph`, and call `invoke`. One node calls the chat model through `create_chat_model`.
- [x] **Edges and conditional routing**: [`lessons/conditional_routing.py`](lessons/conditional_routing.py). A model node labels the question, and `add_conditional_edges` routes to one of two answer nodes.
- [x] **Reducers and messages**: [`lessons/reducers_and_messages.py`](lessons/reducers_and_messages.py). Keep a growing message history with `Annotated[..., add_messages]`, so each node's reply is appended instead of replacing the list.
- [x] **Tool-calling loop**: [`lessons/tool_loop.py`](lessons/tool_loop.py). Build the model -> tools -> model loop by hand with `ToolNode` and `tools_condition`.
- [x] **Checkpointers**: [`lessons/checkpointers.py`](lessons/checkpointers.py). Persist memory across process restarts with `SqliteSaver` and `thread_id` (replacing `RunnableWithMessageHistory`).
- [x] **Streaming modes**: [`lessons/streaming.py`](lessons/streaming.py). Compare `updates`, `values`, and `messages` streaming on the same graph run.
- [x] **Human-in-the-loop**: [`lessons/human_in_the_loop.py`](lessons/human_in_the_loop.py). Pause with `interrupt()` and resume with `Command(resume=...)`.
- [x] **Interactive graph**: [`lessons/interactive_graph.py`](lessons/interactive_graph.py). Combine tools, checkpoints, streaming, and interrupts in one chat graph.

## Lesson Notes

### State and nodes

- The state is a `TypedDict`. Every node receives the full state and returns a dictionary with only the keys it changes. LangGraph merges that dictionary into the state.
- `START` and `END` are special node names. Edges define the order. This lesson uses only plain edges, so the path is fixed.
- The graph is built with `StateGraph(...)`, then `compile()` turns it into a runnable object. Use `invoke` to run it and get the final state back.
- The `answer_question` node calls the model, so start Ollama or set `GROQ_API_KEY` first. The shared flags (`--provider`, `--model`, `--temperature`, `--max-tokens`) apply to that call.
- The node receives the model through `functools.partial`, so the node itself stays a plain function of the state.

### Edges and conditional routing

- `add_conditional_edges(source, route, path_map)` runs `route` on the state after `source` finishes. The string it returns is looked up in `path_map` to pick the next node.
- The classify node reads the label from the last word of the reply, because small models often add extra text before the label.
- Both branches end at `write_report`, so the graph still finishes in one place.

### Reducers and messages

- A reducer is set in the state type: `Annotated[List[AnyMessage], add_messages]`. Without it, each node's update replaces the previous value.
- `add_messages` appends each returned message to the list, so the second model node sees the first reply.
- The lesson's verification also showed the difference: two writes to a plain list leave only the last message.

### Tool-calling loop

- `call_model` binds `get_current_time` and `days_until` to the model.
- `tools_condition` is a built-in router: if the last `AIMessage` has `tool_calls`, it routes to `tools` (`ToolNode`); otherwise it routes to `END`.
- The plain edge `tools -> call_model` creates the loop so the model sees tool results and decides whether to call another tool or give a final answer.
- Use `qwen8b`, `groq`, or `gemini` for tool calling (`phi4mini` does not call tools reliably).

### Human-in-the-loop

- `interrupt(payload)` pauses the run, saves a checkpoint, and returns the payload to the caller.
- `graph.invoke(Command(resume=answer), config=...)` restarts the paused node, and `interrupt()` returns `answer`.
- The paused node runs again from the top on resume, so keep code before `interrupt()` free of side effects.
- Interrupts need a checkpointer. This lesson uses `InMemorySaver` because pause and resume happen in one run.
- `SqliteSaver.from_conn_string(str(checkpoint_db_path()))` persists checkpoints to a local SQLite file so memory survives process restarts. The file lives in `~/.cache/python-langgraph-lab/checkpoints.db`, outside the project, because OneDrive sync caused `disk I/O error` writes.
- Pass `config={"configurable": {"thread_id": "session-1"}}` to `invoke` so LangGraph loads prior messages from disk — each run only passes the new `HumanMessage`.
- `graph.get_state(config)` reads back the saved state; delete `~/.cache/python-langgraph-lab/checkpoints.db` to reset the conversation.