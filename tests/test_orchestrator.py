"""Orchestrator should build each agent once, not once per detected item.

The real agent modules pull in heavy ML dependencies (torch, transformers,
easyocr, selenium), so they are replaced with lightweight fakes that count
how many times they are constructed.
"""
import os
import runpy
import sys
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fake_agent(name, execute_result, counter):
    class FakeAgent:
        def __init__(self, cfg):
            counter[name] = counter.get(name, 0) + 1

        def execute(self, *args):
            return execute_result() if callable(execute_result) else execute_result

    return FakeAgent


class OrchestratorAgentReuseTest(unittest.TestCase):
    def test_agents_built_once_for_multiple_detections(self):
        counter = {}
        detections = [{"bbox": [0, 0, 10, 10]} for _ in range(3)]

        fakes = {
            "yaml": types.SimpleNamespace(
                safe_load=lambda stream: {"input": {"raw_image": "raw.jpg"}}
            ),
            "agents.preprocess": types.SimpleNamespace(
                PreprocessingAgent=_fake_agent("preprocess", "cleaned.jpg", counter)
            ),
            "agents.detect": types.SimpleNamespace(
                DetectionAgent=_fake_agent("detect", detections, counter)
            ),
            "agents.classify": types.SimpleNamespace(
                ClassificationAgent=_fake_agent(
                    "classify", lambda: {"category": "shirt"}, counter
                )
            ),
            "agents.querygen": types.SimpleNamespace(
                QueryGenAgent=_fake_agent(
                    "querygen", lambda: {"text_queries": ["shirt"]}, counter
                )
            ),
            "agents.search": types.SimpleNamespace(
                SearchAggregatorAgent=_fake_agent("search", {}, counter)
            ),
            "agents.curate": types.SimpleNamespace(
                CurationAgent=_fake_agent("curate", {}, counter)
            ),
            "agents.format": types.SimpleNamespace(
                FormatterAgent=_fake_agent("format", "done", counter)
            ),
            "utils.image_utils": types.SimpleNamespace(
                crop_image=lambda image, bbox: "crop.jpg"
            ),
        }
        # Parent packages for the stubbed submodules.
        fakes["agents"] = types.ModuleType("agents")
        fakes["utils"] = types.ModuleType("utils")

        saved = {name: sys.modules.get(name) for name in list(fakes) + ["orchestrator"]}
        sys.modules.update(fakes)
        sys.modules.pop("orchestrator", None)
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        old_cwd = os.getcwd()
        try:
            os.chdir(REPO_ROOT)
            runpy.run_module("orchestrator", run_name="__main__")
        finally:
            os.chdir(old_cwd)
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.assertEqual(counter.get("classify"), 1)
        self.assertEqual(counter.get("querygen"), 1)


if __name__ == "__main__":
    unittest.main()
