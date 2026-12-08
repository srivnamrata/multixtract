"""Unit tests for multixtract.cli provider selection."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
        with pytest.raises(ValueError, match="provider 'openai' requires --api-key"):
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

    def test_unrecognised_provider_env_falls_back_to_auto(self, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        # An unrecognised value should log a warning and fall back to "none"
        # (no API keys present → auto resolves to none).
        vision, embedder = cli._build_ai_providers(_args(provider="bogus-provider"))
        assert vision is None
        assert embedder is None


# ---------------------------------------------------------------------------
# _run_single
# ---------------------------------------------------------------------------

def _make_pipeline(result=None, side_effect=None):
    mock = MagicMock()
    if side_effect:
        mock.process.side_effect = side_effect
    else:
        mock.process.return_value = result or _make_result()
    return mock


def _make_result(base_name="report", pages=1, chunks=2, images=0, filter_stats=None):
    r = MagicMock()
    r.base_name = base_name
    r.document = {"pgs": [{}] * pages}
    r.chunks = [{}] * chunks
    r.image_index = [{}] * images
    r.filter_stats = filter_stats
    return r


def _single_args(path, **kw):
    defaults = {
        "inputs": [path],
        "out": "./output",
        "split_chunks": False,
        "verbose": False,
    }
    defaults.update(kw)
    return SimpleNamespace(**defaults)


class TestRunSingle:
    def test_prints_summary_on_success(self, tmp_path, capsys) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        pipeline = _make_pipeline()
        cli._run_single(_single_args(str(f)), pipeline)
        out = capsys.readouterr().out
        assert "report" in out
        assert "chunks" in out

    def test_prints_filter_stats_when_present(self, tmp_path, capsys) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        pipeline = _make_pipeline(result=_make_result(filter_stats={"solid": 2}))
        cli._run_single(_single_args(str(f)), pipeline)
        out = capsys.readouterr().out
        assert "filter" in out.lower()

    def test_missing_file_exits_1(self, tmp_path) -> None:
        args = _single_args(str(tmp_path / "ghost.pdf"))
        with pytest.raises(SystemExit) as exc:
            cli._run_single(args, _make_pipeline())
        assert exc.value.code == 1

    def test_value_error_exits_1(self, tmp_path) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        pipeline = _make_pipeline(side_effect=ValueError("bad input"))
        with pytest.raises(SystemExit) as exc:
            cli._run_single(_single_args(str(f)), pipeline)
        assert exc.value.code == 1

    def test_generic_exception_exits_1(self, tmp_path) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        pipeline = _make_pipeline(side_effect=RuntimeError("unexpected"))
        with pytest.raises(SystemExit) as exc:
            cli._run_single(_single_args(str(f)), pipeline)
        assert exc.value.code == 1


# ---------------------------------------------------------------------------
# _run_batch
# ---------------------------------------------------------------------------

def _batch_args(inputs, **kw):
    defaults = {
        "inputs": inputs,
        "out": "./output",
        "workers": 2,
        "split_chunks": False,
    }
    defaults.update(kw)
    return SimpleNamespace(**defaults)


class TestRunBatch:
    def _make_batch_result(self, succeeded=1, skipped=0, failed=0, failures=None):
        from multixtract.batch import BatchResult
        return BatchResult(succeeded=succeeded, skipped=skipped, failed=failed,
                           failures=failures or [])

    def test_prints_summary_on_success(self, tmp_path, capsys) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        batch_result = self._make_batch_result(succeeded=1)
        pipeline = _make_pipeline()
        mock_processor = MagicMock()
        mock_processor.process_inputs.return_value = batch_result
        with patch("multixtract.batch.BatchProcessor", return_value=mock_processor):
            cli._run_batch(_batch_args([str(f)]), pipeline)
        out = capsys.readouterr().out
        assert "Batch complete" in out
        assert "1" in out

    def test_exits_1_when_failures_present(self, tmp_path) -> None:
        from pathlib import Path

        from multixtract.batch import DocumentFailure
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        failure = DocumentFailure(path=Path(f), error=RuntimeError("boom"))
        batch_result = self._make_batch_result(failed=1, failures=[failure])
        pipeline = _make_pipeline()
        mock_processor = MagicMock()
        mock_processor.process_inputs.return_value = batch_result
        with patch("multixtract.batch.BatchProcessor", return_value=mock_processor):
            with pytest.raises(SystemExit) as exc:
                cli._run_batch(_batch_args([str(f)]), pipeline)
        assert exc.value.code == 1

    def test_no_exit_when_no_failures(self, tmp_path) -> None:
        f = tmp_path / "doc.pdf"
        f.write_bytes(b"%PDF")
        batch_result = self._make_batch_result(succeeded=1)
        pipeline = _make_pipeline()
        mock_processor = MagicMock()
        mock_processor.process_inputs.return_value = batch_result
        with patch("multixtract.batch.BatchProcessor", return_value=mock_processor):
            cli._run_batch(_batch_args([str(f)]), pipeline)  # must not raise
