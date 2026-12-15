<div align="center">

# Python-LangGraph-Lab

[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/) [![Python](https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue)](https://www.python.org/)

A hands-on repository for learning LangGraph from scratch.

</div>

Each LangGraph topic has its own file in `lessons/`. Shared setup (CLI parsing and provider configuration) lives in `config.py` and `providers.json`, so the lesson files only contain LangGraph code.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured OpenAI-compatible providers:
  - **Ollama** running locally at `http://localhost:11434/v1`, with `qwen3:4b` (`qwen4b`, default), `qwen3:8b` (`qwen8b`), and `phi4-mini` (`phi4mini`)
  - **Groq** with a `GROQ_API_KEY` environment variable

## Getting Started

Install dependencies:

```bash
uv sync
```

Run a lesson by passing its module name to `python -m`. Each lesson takes the same optional prompt as an argument:

```bash
uv run python -m lessons.state_and_nodes "What is a LangGraph state?"
```

Or run the latest lesson (`state_and_nodes`) through the entry point, or pick any lesson with `--lesson`:

```bash
uv run python main.py "What is a LangGraph state?"
uv run python main.py --lesson state_and_nodes "What is a LangGraph state?"
```

Or run interactively (you will be prompted to type a question):

```bash
uv run python main.py
```

## Configuration

Put your settings in a `.env` file at the project root. VS Code loads it into the integrated terminal when `python.terminal.useEnvFile` is enabled, so no extra code is needed to read it.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama` or `groq`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `--provider groq` or `LLM_PROVIDER=groq`.

### CLI Options

| Flag | Description |
| --- | --- |
| `--lesson` | Lesson to run via `main.py` (defaults to the latest lesson, `state_and_nodes`). |
| `prompt` | Positional prompt text. Omit to enter interactively. |
| `--provider` | Provider key from `providers.json` (`ollama` or `groq`). |
| `--model` | Model alias from `providers.json` (e.g. `qwen4b`, `qwen8b`) or full model name. |
| `--reasoning-effort` | Override the provider's reasoning effort (e.g. `low`, `medium`, `high`). |
| `--temperature` | Sampling temperature (`0` is most deterministic). Applies to every lesson that calls a model. |
| `--max-tokens` | Maximum number of tokens in the reply. Applies to every lesson that calls a model. |

## Project Structure

- `lessons/`: One file per LangGraph topic. Read and edit these while learning. New lessons are registered in `lessons/__init__.py`.
  - `state_and_nodes.py`: Define a `TypedDict` state, write nodes that return partial updates, and wire them with `START`, edges, and `END`. One node calls the chat model to answer the question.
- `main.py`: Entry point that runs the latest lesson by default, or any lesson via `--lesson`.
- `config.py`: CLI argument parsing, environment variable lookup, provider config loading, and `create_chat_model`.
- `providers.json`: Provider endpoints, default models, and reasoning settings.
- `.env.example`: Template for the local `.env` file.

## Learning Progress

Each lesson builds on the one before it. Items are checked off after they are tested live.

- [ ] **State and nodes**: [`lessons/state_and_nodes.py`](lessons/state_and_nodes.py). Define a `TypedDict` state, write nodes that return partial updates, connect them in a `StateGraph`, and call `invoke`. One node calls the chat model through `create_chat_model`.
- [ ] **Edges and conditional routing**: Branch to different nodes with `add_conditional_edges`.
- [ ] **Reducers and messages**: Append to state with `Annotated` reducers and `add_messages`.
- [ ] **Tool-calling loop**: Build the model -> tools -> model loop by hand with `ToolNode` and a conditional edge.
- [ ] **Checkpointers**: Keep memory across turns with `InMemorySaver` and `thread_id` (replacing `RunnableWithMessageHistory`).
- [ ] **Streaming modes**: Compare `updates`, `values`, and `messages` streaming.
- [ ] **Human-in-the-loop**: Pause with `interrupt()` and resume with `Command(resume=...)`.
- [ ] **Interactive graph**: Combine tools, checkpoints, streaming, and interrupts in one chat graph.

## Lesson Notes

### State and nodes

- The state is a `TypedDict`. Every node receives the full state and returns a dictionary with only the keys it changes. LangGraph merges that dictionary into the state.
- `START` and `END` are special node names. Edges define the order. This lesson uses only plain edges, so the path is fixed.
- The graph is built with `StateGraph(...)`, then `compile()` turns it into a runnable object. Use `invoke` to run it and get the final state back.
- The `answer_question` node calls the model, so start Ollama or set `GROQ_API_KEY` first. The shared flags (`--provider`, `--model`, `--temperature`, `--max-tokens`) apply to that call.
- The node receives the model through `functools.partial`, so the node itself stays a plain function of the state.