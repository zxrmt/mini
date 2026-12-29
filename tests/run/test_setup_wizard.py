import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

from minisweagent.config import builtin_config_dir
from minisweagent.run.utilities.setup_wizard import (
    MINIMAX_MODEL_REGISTRY,
    MODEL_REGISTRY_FILENAME,
    REGISTRY_PATH_KEY,
    Provider,
    _detect_provider,
    _fetch_models,
    _model_options,
    run_effort_picker,
    run_model_picker,
    run_setup_wizard,
)


def _run_wizard(
    config_file, answers: list[str], env: dict[str, str] | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Returns what the wizard wrote and the process environment it left behind."""
    with (
        patch("minisweagent.run.utilities.setup_wizard.global_config_file", config_file),
        patch("minisweagent.run.utilities.setup_wizard.prompt", side_effect=answers),
        patch("minisweagent.run.utilities.setup_wizard.console.print"),
        patch.dict(os.environ, env or {}, clear=True),
    ):
        return run_setup_wizard(), dict(os.environ)


def test_wizard_writes_provider_model_effort_and_key(tmp_path):
    """Picking Kimi (5) -> base URL -> key -> its only model (1) -> high effort (5) writes every variable it needs."""
    config_file = tmp_path / ".env"

    settings, _ = _run_wizard(config_file, ["5", "https://api.kimi.com/coding/v1", "sk-kimi", "1", "5"])

    assert settings == {
        "MSWEA_CONFIGURED": "true",
        "MSWEA_NOTIFY_CHANNEL": "terminal_bell",
        "MSWEA_COST_TRACKING": "ignore_errors",
        "MSWEA_MODEL_NAME": "openai/kimi-for-coding",
        "MSWEA_REASONING_EFFORT": "high",
        "OPENAI_BASE_URL": "https://api.kimi.com/coding/v1",
        "OPENAI_API_BASE": "https://api.kimi.com/coding/v1",
        "OPENAI_API_KEY": "sk-kimi",
        REGISTRY_PATH_KEY: str(tmp_path / MODEL_REGISTRY_FILENAME),
    }
    content = config_file.read_text()
    assert "MSWEA_MODEL_NAME='openai/kimi-for-coding'" in content
    assert "MSWEA_REASONING_EFFORT='high'" in content
    assert "MSWEA_NOTIFY_CHANNEL='terminal_bell'" in content
    assert "MSWEA_COST_TRACKING='ignore_errors'" in content
    assert "OPENAI_API_BASE='https://api.kimi.com/coding/v1'" in content
    assert "OPENAI_API_KEY='sk-kimi'" in content
    assert "MSWEA_CONFIGURED='true'" in content


def test_setup_installs_the_minimax_model_registry(tmp_path):
    """`/setup` copies the bundled MiniMax registry next to the config file, whatever provider is picked."""
    config_file = tmp_path / ".env"

    settings, process_env = _run_wizard(config_file, ["1", "sk-ant", "1", "5"])

    registry = tmp_path / MODEL_REGISTRY_FILENAME
    assert MINIMAX_MODEL_REGISTRY == builtin_config_dir / "minimax_model_registry.json"
    assert json.loads(registry.read_text()) == json.loads(MINIMAX_MODEL_REGISTRY.read_text())
    assert json.loads(registry.read_text())["MiniMax-M4"]["supports_adaptive_thinking"] is True
    # The registry is only loaded when the variable points at it, so `/setup` has to set it too.
    assert settings[REGISTRY_PATH_KEY] == process_env[REGISTRY_PATH_KEY] == str(registry)
    assert f"{REGISTRY_PATH_KEY}='{registry}'" in config_file.read_text()


def test_setup_does_not_hijack_a_registry_path_configured_elsewhere(tmp_path):
    """A registry the user pointed at themselves keeps its entries and its path."""
    config_file = tmp_path / ".env"
    env = {REGISTRY_PATH_KEY: "/elsewhere/registry.json"}

    settings, process_env = _run_wizard(config_file, ["1", "sk-ant", "1", "5"], env)

    assert REGISTRY_PATH_KEY not in settings
    assert process_env[REGISTRY_PATH_KEY] == "/elsewhere/registry.json"
    assert REGISTRY_PATH_KEY not in config_file.read_text()
    # The MiniMax registry is still installed, so it can be merged into the configured one by hand.
    assert (tmp_path / MODEL_REGISTRY_FILENAME).is_file()


def test_installed_registry_makes_litellm_forward_the_reasoning_effort(tmp_path):
    """Without a registry entry litellm drops `reasoning_effort` for MiniMax-M4 instead of sending it."""
    from litellm.utils import get_optional_params, register_model

    register_model(json.loads(MINIMAX_MODEL_REGISTRY.read_text()))
    params = get_optional_params(
        model="MiniMax-M4", custom_llm_provider="anthropic", reasoning_effort="high", drop_params=True
    )

    # MiniMax-M4 only understands adaptive thinking plus `output_config.effort`.
    assert params["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert params["output_config"] == {"effort": "high"}


def test_pickers_do_not_install_the_model_registry(tmp_path):
    """Only the full wizard installs the registry; `/model` and `/effort` leave it alone."""
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_MODEL_NAME='anthropic/claude-opus-4-6-20260205'\n")
    env = {"MSWEA_MODEL_NAME": "anthropic/claude-opus-4-6-20260205"}
    with (
        patch("minisweagent.run.utilities.setup_wizard.global_config_file", config_file),
        patch("minisweagent.run.utilities.setup_wizard.prompt", side_effect=["2", "5"]),
        patch("minisweagent.run.utilities.setup_wizard.console.print"),
        patch.dict(os.environ, env, clear=True),
    ):
        run_model_picker()
        run_effort_picker()

    assert not (tmp_path / MODEL_REGISTRY_FILENAME).exists()


def test_defaults_are_written_for_a_fresh_config_file(tmp_path):
    """A brand new .env should be usable without ever hand-editing it."""
    config_file = tmp_path / ".env"

    # Empty answers for the effort accept the suggested default ("high").
    settings, _ = _run_wizard(config_file, ["1", "sk-ant", "1", ""])

    assert settings["MSWEA_CONFIGURED"] == "true"
    assert settings["MSWEA_REASONING_EFFORT"] == "high"
    assert settings["MSWEA_NOTIFY_CHANNEL"] == "terminal_bell"
    assert settings["MSWEA_COST_TRACKING"] == "ignore_errors"
    content = config_file.read_text()
    assert "MSWEA_CONFIGURED='true'" in content
    assert "MSWEA_REASONING_EFFORT='high'" in content
    assert "MSWEA_NOTIFY_CHANNEL='terminal_bell'" in content
    assert "MSWEA_COST_TRACKING='ignore_errors'" in content


def test_notify_and_cost_tracking_defaults_survive_an_unset_effort(tmp_path):
    """Only the effort is optional; the other defaults are always written."""
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_NOTIFY_CHANNEL=none\nMSWEA_COST_TRACKING='default'\n")

    settings, _ = _run_wizard(config_file, ["1", "sk-ant", "1", "1"])

    assert settings["MSWEA_NOTIFY_CHANNEL"] == "terminal_bell"
    assert settings["MSWEA_COST_TRACKING"] == "ignore_errors"
    assert "MSWEA_REASONING_EFFORT" not in settings
    content = config_file.read_text()
    assert "MSWEA_NOTIFY_CHANNEL='terminal_bell'" in content
    assert "MSWEA_COST_TRACKING='ignore_errors'" in content
    assert "MSWEA_REASONING_EFFORT" not in content


def test_switching_provider_clears_stale_base_url_but_keeps_other_api_keys(tmp_path):
    """The old provider's base URL would silently redirect the new one, so it has to go."""
    config_file = tmp_path / ".env"
    config_file.write_text(
        "MSWEA_MODEL_NAME='anthropic/glm-5.3'\n"
        "ANTHROPIC_BASE_URL='https://api.z.ai/api/anthropic'\n"
        "ANTHROPIC_API_BASE='https://api.z.ai/api/anthropic'\n"
        "ANTHROPIC_API_KEY='sk-glm'\n"
        "MSWEA_REASONING_EFFORT='high'\n"
    )
    env = {
        "MSWEA_MODEL_NAME": "anthropic/glm-5.3",
        "ANTHROPIC_BASE_URL": "https://api.z.ai/api/anthropic",
        "ANTHROPIC_API_BASE": "https://api.z.ai/api/anthropic",
        "ANTHROPIC_API_KEY": "sk-glm",
        "MSWEA_REASONING_EFFORT": "high",
    }

    # Provider 2 (OpenAI, no base URL of its own) -> key -> first model -> medium effort (4).
    settings, process_env = _run_wizard(config_file, ["2", "sk-openai", "1", "4"], env)

    # The current process must not keep using the endpoint we just removed.
    assert "ANTHROPIC_BASE_URL" not in process_env
    assert process_env["OPENAI_API_KEY"] == "sk-openai"
    assert process_env["MSWEA_MODEL_NAME"] == "openai/gpt-5.4"
    assert "ANTHROPIC_BASE_URL" not in settings
    content = config_file.read_text()
    assert "ANTHROPIC_BASE_URL" not in content
    assert "ANTHROPIC_API_BASE" not in content
    assert "MSWEA_MODEL_NAME='openai/gpt-5.4'" in content
    assert "MSWEA_REASONING_EFFORT='medium'" in content
    # API keys are additive: the Anthropic one stays available for a later switch back.
    assert "ANTHROPIC_API_KEY='sk-glm'" in content


def test_leaving_effort_unset_removes_a_previously_configured_one(tmp_path):
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_REASONING_EFFORT='high'\n")

    settings, _ = _run_wizard(config_file, ["1", "sk-ant", "1", "1"], {"MSWEA_REASONING_EFFORT": "high"})

    assert "MSWEA_REASONING_EFFORT" not in settings
    assert "MSWEA_REASONING_EFFORT" not in config_file.read_text()


def test_glm_skips_the_effort_question_and_clears_a_previous_effort(tmp_path):
    """Z.ai ignores effort levels, so a leftover effort would only make litellm warn on every step."""
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_REASONING_EFFORT='max'\n")

    # GLM (8) -> blank base URL (skips loading the model list) -> key -> first model. No effort answer.
    settings, process_env = _run_wizard(config_file, ["8", "", "sk-glm", "1"], {"MSWEA_REASONING_EFFORT": "max"})

    assert settings["MSWEA_MODEL_NAME"] == "anthropic/glm-5.3"
    assert "MSWEA_REASONING_EFFORT" not in settings
    assert "MSWEA_REASONING_EFFORT" not in process_env
    assert "MSWEA_REASONING_EFFORT" not in config_file.read_text()


def test_stepfun_uses_the_openai_endpoint_so_reasoning_effort_reaches_the_model(tmp_path):
    """litellm rejects reasoning_effort on the Anthropic route of step-5, but passes it on the OpenAI one."""
    config_file = tmp_path / ".env"

    # StepFun (11) -> default base URL -> key -> step-5 (1) -> max effort (6)
    settings, _ = _run_wizard(config_file, ["11", "https://api.stepfun.ai/step_plan/v1", "sk-step", "1", "6"])

    assert settings["MSWEA_MODEL_NAME"] == "openai/step-5"
    assert settings["MSWEA_REASONING_EFFORT"] == "max"
    assert settings["OPENAI_BASE_URL"] == settings["OPENAI_API_BASE"] == "https://api.stepfun.ai/step_plan/v1"
    assert settings["OPENAI_API_KEY"] == "sk-step"
    assert "ANTHROPIC_API_BASE" not in settings


def test_openscale_uses_the_openai_endpoint_and_keeps_the_vendor_in_the_model_name(tmp_path):
    config_file = tmp_path / ".env"

    # OpenScale (12) -> default base URL -> key -> deepseek-v4.1-flash (1) -> high effort (5)
    settings, _ = _run_wizard(config_file, ["12", "https://api.openscale.so/v1", "sk-scale", "1", "5"])

    assert settings["MSWEA_MODEL_NAME"] == "openai/deepseek/deepseek-v4.1-flash"
    assert settings["MSWEA_REASONING_EFFORT"] == "high"
    assert settings["OPENAI_BASE_URL"] == settings["OPENAI_API_BASE"] == "https://api.openscale.so/v1"
    assert settings["OPENAI_API_KEY"] == "sk-scale"
    assert "ANTHROPIC_API_BASE" not in settings


def test_tarka_uses_the_openai_endpoint(tmp_path):
    config_file = tmp_path / ".env"

    # Tarka (13) -> default base URL -> key -> deepseek-v4.1-flash (1) -> high effort (5)
    settings, _ = _run_wizard(config_file, ["13", "https://tarka.rest/v1", "tk_live_test", "1", "5"])

    assert settings["MSWEA_MODEL_NAME"] == "openai/deepseek-v4.1-flash"
    assert settings["MSWEA_REASONING_EFFORT"] == "high"
    assert settings["OPENAI_BASE_URL"] == settings["OPENAI_API_BASE"] == "https://tarka.rest/v1"
    assert settings["OPENAI_API_KEY"] == "tk_live_test"
    assert "ANTHROPIC_API_BASE" not in settings


def test_custom_model_name_via_other_entry(tmp_path):
    """Anthropic offers 2 models, so entry 3 is 'Other' and the next answer is free text."""
    config_file = tmp_path / ".env"

    settings, _ = _run_wizard(config_file, ["1", "", "3", "anthropic/claude-haiku-4-5-20251001", "3"])

    assert settings["MSWEA_MODEL_NAME"] == "anthropic/claude-haiku-4-5-20251001"
    assert settings["MSWEA_REASONING_EFFORT"] == "low"
    # A blank API key keeps whatever is already configured instead of writing an empty one.
    assert "ANTHROPIC_API_KEY" not in settings


def test_custom_provider_asks_for_the_model_name_directly(tmp_path):
    """Provider 16 has no suggestions, so the model question is a plain text prompt."""
    config_file = tmp_path / ".env"

    settings, _ = _run_wizard(config_file, ["16", "https://my.host/v1", "sk-custom", "openai/my-model", "1"])

    assert settings["MSWEA_MODEL_NAME"] == "openai/my-model"
    assert settings["OPENAI_BASE_URL"] == settings["OPENAI_API_BASE"] == "https://my.host/v1"


def test_invalid_selection_is_rejected_until_a_valid_one_is_given(tmp_path):
    config_file = tmp_path / ".env"

    settings, _ = _run_wizard(config_file, ["99", "abc", "3", "", "1", "1"])

    assert settings["MSWEA_MODEL_NAME"] == "gemini/gemini-3-pro-preview"


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"ANTHROPIC_BASE_URL": "https://api.z.ai/api/anthropic"}, "GLM (Z.ai)"),
        ({"OPENAI_API_BASE": "https://api.deepseek.com"}, "DeepSeek"),
        ({"OLLAMA_API_BASE": "http://localhost:11434"}, "Ollama (local)"),
        ({"ANTHROPIC_API_BASE": "https://api.minimax.io/anthropic"}, "MiniMax"),
        ({"OPENAI_API_BASE": "https://token-plan-sgp.xiaomimimo.com/v1"}, "Xiaomi MiMo"),
        # A base URL wins over the model name: `anthropic/` here is GLM, not Anthropic.
        (
            {"MSWEA_MODEL_NAME": "anthropic/glm-5.3", "ANTHROPIC_API_BASE": "https://api.z.ai/api/anthropic"},
            "GLM (Z.ai)",
        ),
        ({"MSWEA_MODEL_NAME": "anthropic/claude-opus-4-6-20260205"}, "Anthropic"),
        ({"MSWEA_MODEL_NAME": "openai/gpt-5.4"}, "OpenAI"),
        ({"MSWEA_MODEL_NAME": "ollama_chat/whatever"}, ""),
        ({}, ""),
    ],
)
def test_detect_provider(env, expected):
    with patch.dict(os.environ, env, clear=True):
        assert _detect_provider() == expected


class _ModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = {"data": [{"id": "chat-a", "type": "chat"}, {"id": "embed", "type": "embedding"}, {"id": "chat-b"}]}
        self.send_response(200 if self.path == "/v1/models" and self.headers["Authorization"] == "Bearer sk" else 401)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def models_server():
    server = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_fetch_models_keeps_chat_models_and_falls_back_on_errors(models_server):
    assert _fetch_models(models_server + "/models", "sk", "openai") == ["openai/chat-a", "openai/chat-b"]
    assert _fetch_models(models_server + "/models", "wrong-key", "openai") == []
    assert _fetch_models(models_server + "/other", "sk", "openai") == []


def test_model_options_use_the_provider_prefix_and_a_models_url_outside_the_base_url(models_server):
    """Z.ai talks Anthropic under one base URL but lists its models on a separate OpenAI-style URL."""
    zai = Provider("Z", ["anthropic/glm"], models_path=models_server + "/models")
    assert _model_options(zai, "https://elsewhere.invalid/anthropic", "sk") == ["anthropic/chat-a", "anthropic/chat-b"]
    assert _model_options(zai, "https://elsewhere.invalid/anthropic", "bad") == ["anthropic/glm"]
    relative = Provider("R", ["ollama_chat/x"], models_path="/v1/models")
    assert _model_options(relative, models_server.removesuffix("/v1"), "sk") == [
        "ollama_chat/chat-a",
        "ollama_chat/chat-b",
    ]


def test_model_picker_only_changes_the_model(tmp_path):
    """`/model` keeps provider, key and effort, and reports the effort still in effect."""
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_MODEL_NAME='anthropic/claude-opus-4-6-20260205'\nANTHROPIC_API_KEY='sk-ant'\n")
    env = {"MSWEA_MODEL_NAME": "anthropic/claude-opus-4-6-20260205", "MSWEA_REASONING_EFFORT": "low"}
    with (
        patch("minisweagent.run.utilities.setup_wizard.global_config_file", config_file),
        patch("minisweagent.run.utilities.setup_wizard.prompt", side_effect=["2"]),
        patch("minisweagent.run.utilities.setup_wizard.console.print"),
        patch.dict(os.environ, env, clear=True),
    ):
        assert run_model_picker() == {
            "MSWEA_MODEL_NAME": "anthropic/claude-sonnet-4-5-20250929",
            "MSWEA_REASONING_EFFORT": "low",
        }
    assert config_file.read_text() == (
        "MSWEA_MODEL_NAME='anthropic/claude-sonnet-4-5-20250929'\nANTHROPIC_API_KEY='sk-ant'\n"
    )


@pytest.mark.parametrize(
    ("answer", "expected_effort"),
    [("6", "max"), ("1", None)],
)
def test_effort_picker_only_changes_the_effort(tmp_path, answer, expected_effort):
    """`/effort` keeps the model, and `(leave unset)` removes the effort from file and process."""
    config_file = tmp_path / ".env"
    config_file.write_text("MSWEA_MODEL_NAME='openai/gpt-5.4'\nMSWEA_REASONING_EFFORT='high'\n")
    env = {"MSWEA_MODEL_NAME": "openai/gpt-5.4", "MSWEA_REASONING_EFFORT": "high"}
    with (
        patch("minisweagent.run.utilities.setup_wizard.global_config_file", config_file),
        patch("minisweagent.run.utilities.setup_wizard.prompt", side_effect=[answer]),
        patch("minisweagent.run.utilities.setup_wizard.console.print"),
        patch.dict(os.environ, env, clear=True),
    ):
        assert run_effort_picker() == {"MSWEA_MODEL_NAME": "openai/gpt-5.4"} | (
            {"MSWEA_REASONING_EFFORT": expected_effort} if expected_effort else {}
        )
        assert os.getenv("MSWEA_REASONING_EFFORT") == expected_effort
    content = config_file.read_text()
    assert "MSWEA_MODEL_NAME='openai/gpt-5.4'" in content
    assert ("MSWEA_REASONING_EFFORT='max'" in content) == (expected_effort == "max")
    assert "MSWEA_REASONING_EFFORT='high'" not in content
