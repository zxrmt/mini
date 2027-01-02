#!/usr/bin/env python3

"""Guided onboarding: pick a provider, model, reasoning effort and API key, then write everything
to the global config file, so the `.env` file never has to be edited by hand.

Used by `mini-extra config setup`, by the first-run prompt and by the `/setup`, `/model` and `/effort` slash commands.
"""

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import dotenv_values, set_key, unset_key
from rich.console import Console
from rich.panel import Panel

from minisweagent import global_config_file
from minisweagent.config import builtin_config_dir

console = Console(highlight=False)

OPENAI_BASE_KEYS = ("OPENAI_BASE_URL", "OPENAI_API_BASE")
ANTHROPIC_BASE_KEYS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE")
# Cleared whenever the chosen provider doesn't set them: a base URL left over from a previous
# provider silently redirects the new one to the old endpoint.
MANAGED_BASE_URL_KEYS = (*OPENAI_BASE_KEYS, *ANTHROPIC_BASE_KEYS, "OLLAMA_API_BASE")
EFFORTS = ["(leave unset)", "minimal", "low", "medium", "high", "max"]
OTHER = "Other (enter manually)"
MODEL_PROMPT = "Model name (always include the provider, e.g. openai/gpt-5.4): "
# Written on every run so that a freshly configured `.env` is complete and works out of the box
# instead of relying on the user hand-editing the file afterwards.
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_NOTIFY_CHANNEL = "terminal_bell"
DEFAULT_COST_TRACKING = "ignore_errors"
# LiteLLM drops `reasoning_effort` for models it doesn't know, so MiniMax-M4 needs a registry entry
# that declares adaptive thinking. The wizard installs it next to the global config file.
MINIMAX_MODEL_REGISTRY = builtin_config_dir / "minimax_model_registry.json"
MODEL_REGISTRY_FILENAME = "litellm_model_registry.json"
REGISTRY_PATH_KEY = "LITELLM_MODEL_REGISTRY_PATH"


@dataclass
class Provider:
    name: str
    models: list[str] = field(default_factory=list)
    """Suggestions for the model picker; any other name can always be typed in."""
    key_name: str = ""
    """API key variable, empty when the provider needs none."""
    base_url: str = ""
    """Default endpoint, pre-filled in the base URL question."""
    base_url_keys: tuple[str, ...] = ()
    """Variables that carry the base URL. No keys means the provider's own endpoint is used."""
    models_path: str = ""
    """OpenAI-compatible models endpoint (a full URL, or a path below the base URL) that replaces the suggestions."""
    efforts: bool = True
    """Whether the provider accepts reasoning effort levels; if not, the question is skipped and the effort unset."""


PROVIDERS = [
    Provider(
        "Anthropic", ["anthropic/claude-opus-4-6-20260205", "anthropic/claude-sonnet-4-5-20250929"], "ANTHROPIC_API_KEY"
    ),
    Provider("OpenAI", ["openai/gpt-5.4", "openai/gpt-5.4-mini"], "OPENAI_API_KEY"),
    Provider("Gemini", ["gemini/gemini-3-pro-preview"], "GEMINI_API_KEY"),
    Provider(
        "OpenRouter", ["openrouter/anthropic/claude-sonnet-4.5", "openrouter/openai/gpt-5.4"], "OPENROUTER_API_KEY"
    ),
    Provider(
        "Kimi (Moonshot)",
        ["openai/kimi-for-coding"],
        "OPENAI_API_KEY",
        "https://api.kimi.com/coding/v1",
        OPENAI_BASE_KEYS,
    ),
    Provider(
        "DeepSeek",
        ["openai/deepseek-chat", "openai/deepseek-reasoner"],
        "OPENAI_API_KEY",
        "https://api.deepseek.com",
        OPENAI_BASE_KEYS,
    ),
    Provider(
        "OpenCode Zen",
        ["openai/deepseek-v4.1-flash"],
        "OPENAI_API_KEY",
        "https://opencode.ai/zen/go/v1",
        OPENAI_BASE_KEYS,
        "/models",
    ),
    Provider(
        "GLM (Z.ai)",
        ["anthropic/glm-5.3"],
        "ANTHROPIC_API_KEY",
        "https://api.z.ai/api/anthropic",
        ANTHROPIC_BASE_KEYS,
        "https://api.z.ai/api/paas/v4/models",
        efforts=False,  # GLM thinking is only on/off, and on by default
    ),
    Provider(
        "MiniMax",
        ["anthropic/MiniMax-M3.1-Flash-Preview"],
        "ANTHROPIC_API_KEY",
        "https://api.minimax.io/anthropic",
        ANTHROPIC_BASE_KEYS,
        "https://api.minimax.io/v1/models",
    ),
    Provider(
        "Xiaomi MiMo",
        ["openai/mimo-v2.6-pro", "openai/mimo-v2.6-flash"],
        "OPENAI_API_KEY",
        "https://token-plan-sgp.xiaomimimo.com/v1",
        OPENAI_BASE_KEYS,
    ),
    Provider(
        "StepFun (Step Plan)",
        ["openai/step-5", "openai/step-3.7-flash"],
        "OPENAI_API_KEY",
        "https://api.stepfun.ai/step_plan/v1",
        OPENAI_BASE_KEYS,
    ),
    Provider(
        "OpenScale",
        ["openai/deepseek/deepseek-v4.1-flash"],
        "OPENAI_API_KEY",
        "https://api.openscale.so/v1",
        OPENAI_BASE_KEYS,
        "/models",
    ),
    Provider("Tarka", ["openai/deepseek-v4.1-flash"], "OPENAI_API_KEY", "https://tarka.rest/v1", OPENAI_BASE_KEYS),
    Provider(
        "Ollama (local)", ["ollama_chat/qwen3-coder"], "", "http://localhost:11434", ("OLLAMA_API_BASE",), "/v1/models"
    ),
    Provider(
        "Ollama (cloud)",
        ["ollama_chat/deepseek-v4.1-flash"],
        "OLLAMA_API_KEY",
        "https://ollama.com",
        ("OLLAMA_API_BASE",),
        "/v1/models",
    ),
    Provider("Custom (OpenAI-compatible)", [], "OPENAI_API_KEY", "", OPENAI_BASE_KEYS),
    Provider("Custom (Anthropic-compatible)", [], "ANTHROPIC_API_KEY", "", ANTHROPIC_BASE_KEYS),
]

_INTRO = f"""[bold]Let's set up mini.[/bold]

Your answers are written to [bold green]{global_config_file}[/bold green], so you don't have to edit that file yourself.
Press [bold green]Enter[/bold green] to accept the suggested answer shown in brackets.

Find the best model on the leaderboard at https://swebench.com/, more information at https://github.com/zxrmt/mini/blob/main/docs/quickstart.md
"""


def prompt(*args, **kwargs):
    # Defer import to avoid slow import module
    from prompt_toolkit.shortcuts.prompt import prompt as _prompt

    return _prompt(*args, **kwargs)


def _choose(title: str, options: list[str], default: str = "", other_prompt: str = "") -> str:
    """Numbered picker. With `other_prompt`, a last entry lets the user type any value instead."""
    if not options:
        return prompt(other_prompt, default=default).strip()
    entries = options + ([OTHER] if other_prompt else [])
    default_index = entries.index(default) + 1 if default in entries else 1
    console.print(f"\n[bold yellow]{title}[/bold yellow]")
    for i, entry in enumerate(entries, 1):
        console.print(
            f"  [bold green]{i}[/bold green]. {entry}" + ("  [dim](current)[/dim]" if entry == default else "")
        )
    while True:
        choice = prompt(f"Select 1-{len(entries)} [{default_index}]: ").strip() or str(default_index)
        if not (choice.isdigit() and 1 <= int(choice) <= len(entries)):
            console.print(f"[bold red]Please enter a number between 1 and {len(entries)}.[/bold red]")
            continue
        if other_prompt and int(choice) == len(entries):
            return prompt(other_prompt, default="" if default in entries else default).strip()
        return entries[int(choice) - 1]


def _fuzzy_choose(title: str, options: list[str], default: str = "", other_prompt: str = "") -> str:
    """fzf picker if it is installed, else the numbered one.

    With `other_prompt`, a query that matches nothing is taken as typed. Esc keeps `default`.
    """
    if not (options and shutil.which("fzf") and sys.stdin.isatty()):
        return _choose(title, options, default, other_prompt)
    result = subprocess.run(
        ["fzf", "--print-query", "--reverse", "--height=40%", f"--prompt={title}> "],
        input="\n".join(sorted(options, key=lambda o: o != default)),
        stdout=subprocess.PIPE,
        text=True,
    )
    query, *selection = result.stdout.splitlines() or [""]
    if selection:
        return selection[0]
    if other_prompt and result.returncode != 130 and query.strip():
        return query.strip()
    if default:
        return default
    raise KeyboardInterrupt


def _fetch_models(url: str, api_key: str, prefix: str) -> list[str]:
    """Chat model names from an OpenAI-compatible models endpoint, empty if it can't be loaded."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        console.print(f"[dim]Could not load the model list from {url}, showing suggestions instead.[/dim]")
        return []
    # Some endpoints (e.g. Z.ai) answer a missing key with HTTP 200 and an error body instead of a list.
    return [f"{prefix}/{m['id']}" for m in response.json().get("data", []) if m.get("type", "chat") == "chat"]


def _model_options(provider: Provider, base_url: str, api_key: str) -> list[str]:
    """The provider's live model list (named with the prefix of its suggestions), else the suggestions."""
    if not (provider.models_path and base_url):
        return provider.models
    url = provider.models_path if "://" in provider.models_path else base_url.rstrip("/") + provider.models_path
    return _fetch_models(url, api_key, provider.models[0].split("/")[0]) or provider.models


def _detect_provider() -> str:
    """Best guess at the currently configured provider, used as the picker's default."""
    for provider in PROVIDERS:
        if provider.base_url and provider.base_url in {os.getenv(key, "") for key in provider.base_url_keys}:
            return provider.name
    model_name = os.getenv("MSWEA_MODEL_NAME", "")
    for provider in PROVIDERS:
        if not provider.base_url_keys and any(model_name.startswith(m.split("/")[0] + "/") for m in provider.models):
            return provider.name
    return ""


def _mask(value: str) -> str:
    if not value:
        return "[red]not set[/red]"
    return f"{value[:6]}…{value[-4:]}" if len(value) > 14 else "set"


def _apply(settings: dict[str, str], cleared: list[str]) -> None:
    """Persist the settings and make them effective for the running process."""
    existing = dotenv_values(global_config_file) if global_config_file.exists() else {}
    for key in cleared:
        if key not in settings:
            os.environ.pop(key, None)
            if key in existing:
                unset_key(global_config_file, key)
    for key, value in settings.items():
        set_key(global_config_file, key, value)
        os.environ[key] = value


def _install_minimax_model_registry() -> Path | None:
    """Copy the bundled MiniMax LiteLLM model registry next to the global config file.

    Returns the destination, or None when the bundled file is missing.
    """
    if not MINIMAX_MODEL_REGISTRY.is_file():
        return None
    destination = global_config_file.parent / MODEL_REGISTRY_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(MINIMAX_MODEL_REGISTRY, destination)
    return destination


def _may_point_registry_at(destination: Path) -> bool:
    """Whether `LITELLM_MODEL_REGISTRY_PATH` may be pointed at the installed registry.

    A registry the user configured elsewhere holds their own entries, so it is never hijacked.
    """
    current = os.getenv(REGISTRY_PATH_KEY)
    return not current or Path(current) == destination


def run_setup_wizard() -> dict[str, str]:
    """Ask for provider/model/reasoning effort/API key and persist them. Returns what was written."""
    console.print(_INTRO)
    # Bind the answer first: inlining `_choose` into the generator would re-ask once per provider.
    provider_name = _fuzzy_choose("Provider", [p.name for p in PROVIDERS], _detect_provider())
    provider = next(p for p in PROVIDERS if p.name == provider_name)
    settings = {
        "MSWEA_CONFIGURED": "true",
        "MSWEA_NOTIFY_CHANNEL": DEFAULT_NOTIFY_CHANNEL,
        "MSWEA_COST_TRACKING": DEFAULT_COST_TRACKING,
    }
    cleared = list(MANAGED_BASE_URL_KEYS)

    # Base URL and key come before the model so that the provider's model list can be loaded.
    base_url = ""
    if provider.base_url_keys:
        console.print(f"\n[bold yellow]Base URL[/bold yellow] for {provider.name}")
        base_url = prompt("Base URL: ", default=provider.base_url or os.getenv(provider.base_url_keys[0], "")).strip()
        settings.update({key: base_url for key in provider.base_url_keys if base_url})

    if provider.key_name:
        console.print(
            f"\n[bold yellow]API key[/bold yellow] ({provider.key_name})\n"
            "[dim]Leave blank to keep whatever is already set, e.g. a shell environment variable.[/dim]"
        )
        if api_key := prompt(f"{provider.key_name}: ", default=os.getenv(provider.key_name, "")).strip():
            settings[provider.key_name] = api_key

    api_key = (settings.get(provider.key_name) or os.getenv(provider.key_name, "")) if provider.key_name else ""
    model_name = _fuzzy_choose(
        "Model", _model_options(provider, base_url, api_key), os.getenv("MSWEA_MODEL_NAME", ""), MODEL_PROMPT
    )
    effort = (
        _choose("Reasoning effort", EFFORTS, os.getenv("MSWEA_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT)
        if provider.efforts
        else EFFORTS[0]
    )
    if model_name:
        settings["MSWEA_MODEL_NAME"] = model_name
    if effort in EFFORTS[1:]:
        settings["MSWEA_REASONING_EFFORT"] = effort
    else:
        cleared.append("MSWEA_REASONING_EFFORT")

    registry_file = _install_minimax_model_registry()
    # The registry is only loaded when `LITELLM_MODEL_REGISTRY_PATH` points at it, so point it there.
    registry_active = registry_file is not None and _may_point_registry_at(registry_file)
    if registry_active:
        settings[REGISTRY_PATH_KEY] = str(registry_file)
    _apply(settings, cleared)
    if registry_file is not None and not registry_active:
        console.print(
            f"[dim]Installed the MiniMax model registry at {registry_file}, but {REGISTRY_PATH_KEY} still "
            f"points at {os.getenv(REGISTRY_PATH_KEY)}. Add the MiniMax-M4 entry there for the reasoning "
            "effort to reach the model.[/dim]"
        )
    key_line = (
        f"{provider.key_name}  {_mask(os.getenv(provider.key_name, ''))}" if provider.key_name else "not required"
    )
    console.print(
        Panel(
            f"[bold]Provider[/bold]  {provider.name}\n"
            f"[bold]Model[/bold]     [green]{model_name or '[red]not set[/red]'}[/green]\n"
            f"[bold]Reasoning[/bold] {settings.get('MSWEA_REASONING_EFFORT', 'default')}\n"
            f"[bold]Notify[/bold]    {DEFAULT_NOTIFY_CHANNEL}\n"
            f"[bold]Costs[/bold]     {DEFAULT_COST_TRACKING}\n"
            f"[bold]Base URL[/bold]  {base_url or 'provider default'}\n"
            f"[bold]API key[/bold]   {key_line}\n"
            f"[bold]Saved to[/bold]  [dim]{global_config_file}[/dim]\n"
            f"[bold]Registry[/bold]  [dim]{registry_file or 'not installed'}[/dim]",
            title="Setup complete",
            title_align="left",
            border_style="green",
            expand=False,
        )
    )
    console.print(
        "[dim]Revisit any time with [bold green]/setup[/bold green] or [bold green]mini-extra config setup[/bold green].[/dim]"
    )
    return settings


def run_model_picker() -> dict[str, str]:
    """Pick a model for the already configured provider and persist it. Returns the model and effort in effect."""
    provider = next((p for p in PROVIDERS if p.name == _detect_provider()), Provider("Unknown"))
    base_url = os.getenv(provider.base_url_keys[0], "") if provider.base_url_keys else ""
    model_name = _fuzzy_choose(
        "Model",
        _model_options(provider, base_url, os.getenv(provider.key_name, "") if provider.key_name else ""),
        os.getenv("MSWEA_MODEL_NAME", ""),
        MODEL_PROMPT,
    )
    _apply({"MSWEA_MODEL_NAME": model_name} if model_name else {}, [])
    return _model_settings()


def run_effort_picker() -> dict[str, str]:
    """Pick the reasoning effort only and persist it. Returns the model and effort in effect."""
    if not next((p for p in PROVIDERS if p.name == _detect_provider()), Provider("Unknown")).efforts:
        console.print("[dim]Note: the configured provider ignores the reasoning effort.[/dim]")
    effort = _fuzzy_choose("Reasoning effort", EFFORTS, os.getenv("MSWEA_REASONING_EFFORT") or EFFORTS[0])
    if effort in EFFORTS[1:]:
        _apply({"MSWEA_REASONING_EFFORT": effort}, [])
    else:
        _apply({}, ["MSWEA_REASONING_EFFORT"])
    return _model_settings()


def _model_settings() -> dict[str, str]:
    return {k: v for k in ("MSWEA_MODEL_NAME", "MSWEA_REASONING_EFFORT") if (v := os.getenv(k))}


def run_picker(command: str) -> dict[str, str]:
    """Run the wizard (`/setup`) or a single picker (`/model`, `/effort`) and return the settings in effect."""
    return {"/model": run_model_picker, "/effort": run_effort_picker}.get(command, run_setup_wizard)()
