"""Unit tests for multixtract.cli provider selection."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import multixtract.cli as cli


def _args(**overrides):
    data = {
        "provider": "",
        "api_key": "",
        "azure_endpoint": "",
        "azure_api_version": "2024-10-21",
        "vision_model": "vision-model",
        "embed_model": "embed-model",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


class TestResolveProvider:
    def test_explicit_provider_wins(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        assert cli._resolve_provider(_args(provider="none")) == "none"

    def test_defaults_to_openai_when_api_key_present(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        assert cli._resolve_provider(_args(api_key="cli-key")) == "openai"

    def test_defaults_to_azure_when_endpoint_present(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
        assert cli._resolve_provider(_args()) == "azure-openai"

    def test_defaults_to_none_without_provider_signals(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        assert cli._resolve_provider(_args()) == "none"


class TestBuildAiProviders:
    def test_returns_none_when_provider_disabled(self) -> None:
        vision, embedder = cli._build_ai_providers(_args(provider="none"))
        assert vision is None
        assert embedder is None

    def test_builds_openai_providers(self) -> None:
        from multixtract.providers.openai import OpenAIEmbedder, OpenAIVisionModel

        # OpenAI client is constructed with the key but makes no network calls.
        vision, embedder = cli._build_ai_providers(
            _args(provider="openai", api_key="secret"),
        )
        assert isinstance(vision, OpenAIVisionModel)
        assert vision.model == "vision-model"
        assert isinstance(embedder, OpenAIEmbedder)
        assert embedder.model == "embed-model"

    def test_builds_azure_openai_providers(self) -> None:
        from multixtract.providers.azure import AzureOpenAIEmbedder, AzureOpenAIVisionModel

        # AzureOpenAI builds its own internal client; verify correct type and
        # deployment names are wired — no live network call is made at construction.
        vision, embedder = cli._build_ai_providers(
            _args(
                provider="azure-openai",
                api_key="azure-secret",
                azure_endpoint="https://example.openai.azure.com",
                azure_api_version="2024-10-21",
            ),
        )
        assert isinstance(vision, AzureOpenAIVisionModel)
        assert vision.model == "vision-model"
        assert isinstance(embedder, AzureOpenAIEmbedder)
        assert embedder.model == "embed-model"

    def test_openai_requires_api_key(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="provider 'openai' requires --api-key or OPENAI_API_KEY"):
            cli._build_ai_providers(_args(provider="openai"))

    def test_azure_requires_endpoint(self, monkeypatch) -> None:
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        with pytest.raises(
            ValueError,
            match="provider 'azure-openai' requires --azure-endpoint or AZURE_OPENAI_ENDPOINT",
        ):
            cli._build_ai_providers(_args(provider="azure-openai", api_key="secret"))

    def test_azure_requires_api_key(self, monkeypatch) -> None:
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        with pytest.raises(
            ValueError,
            match="provider 'azure-openai' requires --api-key or AZURE_OPENAI_API_KEY",
        ):
            cli._build_ai_providers(
                _args(provider="azure-openai", azure_endpoint="https://example.openai.azure.com")
            )
