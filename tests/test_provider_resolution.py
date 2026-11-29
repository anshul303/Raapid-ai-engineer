"""Tests for the auto-detect backend resolution. No network/key needed."""
import importlib

import src.config as config


def _reload_with(monkeypatch, provider, key):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    # Set (possibly to "") rather than delete: load_dotenv() never overrides an
    # existing variable, so this keeps a developer's real .env key out of the test.
    monkeypatch.setenv("OPENAI_API_KEY", key or "")
    return importlib.reload(config)


def test_auto_prefers_openai_when_key_present(monkeypatch):
    cfg = _reload_with(monkeypatch, "auto", "sk-test-123")
    assert cfg.resolve_provider() == "openai"


def test_auto_falls_back_to_ollama_without_key(monkeypatch):
    cfg = _reload_with(monkeypatch, "auto", None)
    assert cfg.resolve_provider() == "ollama"


def test_explicit_ollama_is_honored_even_with_key(monkeypatch):
    cfg = _reload_with(monkeypatch, "ollama", "sk-test-123")
    assert cfg.resolve_provider() == "ollama"


def test_explicit_openai_is_honored(monkeypatch):
    cfg = _reload_with(monkeypatch, "openai", "sk-test-123")
    assert cfg.resolve_provider() == "openai"


def teardown_module(module):
    # restore the real config module state for any later-imported tests
    importlib.reload(config)
