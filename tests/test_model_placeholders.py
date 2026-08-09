import pytest

from comfyui_toriigate_T8 import nodes_api


def test_gguf_list_ignores_zero_byte_placeholders(tmp_path, monkeypatch):
    llm = tmp_path / "LLM"
    llm.mkdir()
    (llm / "ToriiGate-empty.gguf").touch()
    (llm / "ToriiGate-valid.gguf").write_bytes(b"model")
    monkeypatch.setattr(nodes_api, "_models_dir", lambda: tmp_path)

    paths = nodes_api._list_llm_gguf_paths(mmproj=False)
    assert "models/LLM/ToriiGate-empty.gguf" not in paths
    assert "models/LLM/ToriiGate-valid.gguf" in paths


def test_gguf_resolver_rejects_zero_byte_placeholder(tmp_path, monkeypatch):
    llm = tmp_path / "LLM"
    llm.mkdir()
    placeholder = llm / "ToriiGate-empty.gguf"
    placeholder.touch()
    monkeypatch.setattr(nodes_api, "_models_dir", lambda: tmp_path)

    with pytest.raises(RuntimeError, match="manifest placeholder"):
        nodes_api._resolve_comfy_relative_path(
            str(placeholder), nodes_api.DEFAULT_LOCAL_MODEL_PATH, "model"
        )
