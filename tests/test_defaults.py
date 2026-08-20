import math
import re
import sys
import unittest
from inspect import signature
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CUSTOM_NODES_ROOT = REPO_ROOT.parent
COMFYUI_ROOT = CUSTOM_NODES_ROOT.parent

for path in (COMFYUI_ROOT, CUSTOM_NODES_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


class ToriiGateDefaultTests(unittest.TestCase):
    def test_vision_max_new_tokens_defaults_to_1024(self):
        from comfyui_toriigate import nodes

        node_cls = nodes.NODE_CLASS_MAPPINGS["ToriiGate_LlamaCppVisionGenerate"]
        optional_inputs = node_cls.INPUT_TYPES()["optional"]

        self.assertEqual(optional_inputs["max_new_tokens"][1]["default"], 1024)
        self.assertEqual(signature(node_cls.generate).parameters["max_new_tokens"].default, 1024)

    def test_captioner_max_new_tokens_defaults_to_1024(self):
        from comfyui_toriigate import nodes

        node_cls = nodes.ToriiGateCaptioner
        optional_inputs = node_cls.INPUT_TYPES()["optional"]

        self.assertEqual(optional_inputs["max_new_tokens"][1]["default"], 1024)
        self.assertEqual(signature(node_cls.caption).parameters["max_new_tokens"].default, 1024)

    def test_invalid_backend_max_new_tokens_falls_back_to_1024(self):
        from comfyui_toriigate import nodes_api

        self.assertEqual(nodes_api._clean_int(math.nan, 1024, 64, 8192), 1024)
        self.assertEqual(nodes_api._clean_int(False, 1024, 64, 8192), 1024)

    def test_frontend_sanitizer_defaults_max_new_tokens_to_1024(self):
        script = (REPO_ROOT / "js" / "toriigate_widget_state.js").read_text(encoding="utf-8")

        self.assertRegex(script, re.compile(r"max_new_tokens:\s*\{\s*default:\s*1024,"))


if __name__ == "__main__":
    unittest.main()
