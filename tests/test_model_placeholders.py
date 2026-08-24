import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
CUSTOM_NODES_ROOT = REPO_ROOT.parent
COMFYUI_ROOT = CUSTOM_NODES_ROOT.parent

for path in (COMFYUI_ROOT, CUSTOM_NODES_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


class ToriiGateModelPlaceholderTests(unittest.TestCase):
    def test_gguf_list_ignores_zero_byte_placeholders(self):
        from comfyui_toriigate import nodes_api

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            llm_dir = models_dir / "LLM"
            llm_dir.mkdir()
            (llm_dir / "ToriiGate-empty.gguf").touch()
            (llm_dir / "ToriiGate-valid.gguf").write_bytes(b"model")

            with patch.object(nodes_api, "_models_dir", return_value=models_dir):
                paths = nodes_api._list_llm_gguf_paths(mmproj=False)

        self.assertNotIn("models/LLM/ToriiGate-empty.gguf", paths)
        self.assertIn("models/LLM/ToriiGate-valid.gguf", paths)

    def test_gguf_resolver_rejects_zero_byte_placeholder(self):
        from comfyui_toriigate import nodes_api

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            llm_dir = models_dir / "LLM"
            llm_dir.mkdir()
            placeholder = llm_dir / "ToriiGate-empty.gguf"
            placeholder.touch()

            with patch.object(nodes_api, "_models_dir", return_value=models_dir):
                with self.assertRaisesRegex(RuntimeError, "manifest placeholder"):
                    nodes_api._resolve_comfy_relative_path(
                        str(placeholder), nodes_api.DEFAULT_LOCAL_MODEL_PATH, "GGUF model"
                    )

    def test_gguf_resolver_accepts_nonempty_model_file(self):
        from comfyui_toriigate import nodes_api

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            llm_dir = models_dir / "LLM"
            llm_dir.mkdir()
            model = llm_dir / "ToriiGate-valid.gguf"
            model.write_bytes(b"model")

            with patch.object(nodes_api, "_models_dir", return_value=models_dir):
                resolved = nodes_api._resolve_comfy_relative_path(
                    str(model), nodes_api.DEFAULT_LOCAL_MODEL_PATH, "GGUF model"
                )

        self.assertEqual(resolved, model.resolve())


if __name__ == "__main__":
    unittest.main()
