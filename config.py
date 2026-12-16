"""
CLI and provider configuration loader for Python-LangGraph-Lab.
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

# Load .env into os.environ without overriding variables already set in the shell.
load_dotenv(Path(__file__).with_name(".env"), override=False)

ChatModel = BaseChatModel

# Default model settings for lessons that build a model. Command-line values override these.
DEFAULT_SETTINGS: Dict[str, object] = {"temperature": 0.2, "max_tokens": 2048}


def checkpoint_db_path() -> Path:
    """Return the SQLite file used for checkpoints, outside the project folder.

    The file lives in the user's cache folder, not in the project, because OneDrive can lock or sync
    files inside the project and cause ``disk I/O error`` while SQLite writes.

    :return: Path to the checkpoint database. Its parent folder is created if missing.
    """
    path = Path.home() / ".cache" / "python-langgraph-lab" / "checkpoints.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class RunConfig:
    """Resolved runtime configuration for a chat model invocation.

    :param prompt: Prompt text to send to the model.
    :param provider: Provider key from ``providers.json``, for example ``gemini``.
    :param model: Model identifier to invoke.
    :param base_url: OpenAI-compatible API base URL for the selected provider.
    :param api_key: API key used to authenticate with the provider.
    :param model_options: Extra provider-specific keyword arguments passed to the model.
    :param use_responses_api: Whether ``ChatOpenAI`` should use the Responses API.
    """

    prompt: str
    provider: str
    model: str
    base_url: Optional[str]
    api_key: str
    model_options: Dict[str, object]
    use_responses_api: bool = True


def _parse_args(providers: Dict[str, Dict[str, object]]) -> argparse.Namespace:
    """Parse CLI arguments for prompt and provider overrides.

    :param providers: Mapping of supported provider names to their config dicts.
    :return: Parsed CLI argument namespace.
    """

    parser = argparse.ArgumentParser(description="Send a prompt to a chat model.")
    parser.add_argument(
        "prompt", nargs="?", help="Prompt to send (interactive if omitted)."
    )
    parser.add_argument(
        "--provider",
        choices=providers,
        default=os.getenv("LLM_PROVIDER", "ollama").casefold(),
        help="Provider to use (default: LLM_PROVIDER or ollama).",
    )
    parser.add_argument(
        "--model",
        help="Model alias from providers.json or full model name (default: provider's default_model).",
    )
    parser.add_argument(
        "--reasoning-effort", help="Override reasoning effort (e.g. low, medium, high)."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature (0 is most deterministic).",
    )
    parser.add_argument(
        "--max-tokens", type=int, help="Maximum number of tokens in the reply."
    )
    return parser.parse_args()


def load_config() -> RunConfig:
    """Load environment, provider defaults, and CLI overrides into a RunConfig.

    :return: Populated ``RunConfig`` ready to initialize a chat model.
    :raises ValueError: If the prompt is empty or a required API key env var is missing.
    """

    providers_path = Path(__file__).with_name("providers.json")
    providers: Dict[str, Dict[str, object]] = json.loads(
        providers_path.read_text(encoding="utf-8")
    )
    args = _parse_args(providers)
    if args.provider not in providers:
        raise ValueError(f"Unsupported provider '{args.provider}'.")

    provider = providers[args.provider]
    model_aliases: Dict[str, str] = dict(provider.get("models") or {})  # type: ignore[arg-type]
    requested_model: str = (args.model or "").strip()
    model: str = (
        model_aliases.get(requested_model, requested_model)
        if requested_model
        else str(provider["default_model"])
    )
    api_key: Optional[str] = (
        str(provider["api_key"])
        if provider["api_key"] is not None
        else os.getenv(str(provider["api_key_env"]))
    )
    if not api_key:
        raise ValueError(
            f"Set {provider['api_key_env']} to use the '{args.provider}' provider."
        )

    use_responses_api: bool = bool(provider.get("use_responses_api", True))
    reasoning_effort: Optional[str] = (
        args.reasoning_effort or str(provider.get("reasoning_effort") or "")
    ).strip() or None
    model_options: Dict[str, object] = {}
    if reasoning_effort:
        if use_responses_api:
            model_options["reasoning"] = {"effort": reasoning_effort}
        else:
            model_options["reasoning_effort"] = reasoning_effort
    if args.temperature is not None:
        if args.provider == "gemini":
            print(
                f"Note: --temperature is not supported for Gemini model '{model}' and will be ignored.",
                file=sys.stderr,
            )
        else:
            model_options["temperature"] = args.temperature
    if args.max_tokens is not None:
        model_options["max_tokens"] = args.max_tokens

    prompt: str = (
        args.prompt if args.prompt is not None else input("Enter prompt: ")
    ).strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    return RunConfig(
        prompt=prompt,
        provider=args.provider,
        model=model,
        base_url=str(provider["base_url"]) if provider.get("base_url") else None,
        api_key=api_key,
        model_options=model_options,
        use_responses_api=use_responses_api,
    )


def create_chat_model(config: RunConfig) -> ChatModel:
    """Create a chat model from the run configuration.

    Most providers speak the OpenAI API, so we use ``ChatOpenAI`` with the provider's base URL.
    Gemini uses ``ChatGoogleGenerativeAI`` instead, because the
    OpenAI-compatible endpoint drops the ``thought_signature`` needed for tool calls on Gemini 3+.

    :param config: Run configuration from the command line and ``providers.json``.
    :return: Configured chat model ready to invoke.
    """
    settings: Dict[str, object] = {**DEFAULT_SETTINGS, **config.model_options}
    if config.provider == "gemini":
        settings.pop("temperature", None)
        return ChatGoogleGenerativeAI(
            model=config.model,
            google_api_key=config.api_key,
            **settings,
        )
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=config.use_responses_api,
        **settings,
    )
