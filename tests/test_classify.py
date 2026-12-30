"""Classification metadata should include the computed pattern.

The classify module pulls in heavy ML dependencies (torch, transformers,
easyocr, opencv) at import time, so they are replaced with lightweight
fakes. The agent is built without __init__ and given fake CLIP/OCR parts,
so run() exercises the real metadata assembly.
"""
import logging
import os
import sys
import tempfile
import types
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeTensor:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def to(self, device):
        return self

    def norm(self, p=2, dim=-1, keepdim=False):
        return FakeTensor(
            np.linalg.norm(self.data, ord=p, axis=dim, keepdims=keepdim)
        )

    def __truediv__(self, other):
        return FakeTensor(self.data / other.data)

    def __matmul__(self, other):
        return FakeTensor(self.data @ other.data)

    @property
    def T(self):
        return FakeTensor(self.data.T)

    def __getitem__(self, idx):
        return FakeTensor(self.data[idx])

    def topk(self, k):
        idx = int(np.argmax(self.data))
        return types.SimpleNamespace(
            indices=[types.SimpleNamespace(item=lambda: idx)]
        )

    def argmax(self):
        idx = int(np.argmax(self.data))
        return types.SimpleNamespace(item=lambda: idx)

    def cpu(self):
        return float(self.data) if self.data.ndim == 0 else self


class FakeProcessor:
    def __call__(self, text, images, return_tensors, padding):
        input_ids = FakeTensor(np.zeros((len(text), 1)))
        input_ids.n_rows = len(text)
        return {
            "pixel_values": FakeTensor([[0.0]]),
            "input_ids": input_ids,
            "attention_mask": FakeTensor([[1.0]]),
        }


class FakeClip:
    def get_image_features(self, pixel_values):
        return FakeTensor([[1.0, 0.0]])

    def get_text_features(self, input_ids, attention_mask):
        mat = np.zeros((input_ids.n_rows, 2))
        mat[0] = [1.0, 0.0]
        if input_ids.n_rows > 1:
            mat[1:] = [0.0, 1.0]
        return FakeTensor(mat)


def _fake_cv2(edge_value):
    cv2 = types.ModuleType("cv2")
    cv2.COLOR_RGB2BGR = 4
    cv2.COLOR_BGR2GRAY = 6
    cv2.TERM_CRITERIA_EPS = 2
    cv2.TERM_CRITERIA_MAX_ITER = 1
    cv2.KMEANS_RANDOM_CENTERS = 0
    cv2.cvtColor = lambda img, code: img
    cv2.kmeans = lambda Z, K, best, criteria, attempts, flags: (
        None,
        np.zeros((len(Z), 1), dtype=np.int32),
        np.array([[10.0, 20.0, 30.0]] * K),
    )
    cv2.Canny = lambda gray, low, high: np.full((4, 4), edge_value, dtype=float)
    return cv2


class ClassificationPatternTest(unittest.TestCase):
    def _run_agent(self, edge_value):
        fakes = {
            "cv2": _fake_cv2(edge_value),
            "torch": types.ModuleType("torch"),
            "transformers": types.SimpleNamespace(
                CLIPProcessor=object, CLIPModel=object
            ),
            "easyocr": types.SimpleNamespace(Reader=object),
        }
        saved = {name: sys.modules.get(name) for name in list(fakes) + ["agents.classify"]}
        sys.modules.update(fakes)
        sys.modules.pop("agents.classify", None)
        if REPO_ROOT not in sys.path:
            sys.path.insert(0, REPO_ROOT)
        old_cwd = os.getcwd()
        try:
            from agents.classify import ClassificationAgent

            agent = ClassificationAgent.__new__(ClassificationAgent)
            agent.categories = ["shirt", "pants"]
            agent.top_k = 1
            agent.gender_labels = ["men", "women", "unisex"]
            agent.device = "cpu"
            agent.clip = FakeClip()
            agent.processor = FakeProcessor()
            agent.num_clusters = 3
            agent.edge_thresh = 0.02
            agent.reader = types.SimpleNamespace(
                readtext=lambda img, detail=0: []
            )
            agent.logger = logging.getLogger("test_classify")

            with tempfile.TemporaryDirectory() as tmp:
                crop = os.path.join(tmp, "crop.png")
                Image.new("RGB", (8, 8), (200, 100, 50)).save(crop)
                os.chdir(tmp)
                return agent.run(crop)
        finally:
            os.chdir(old_cwd)
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    def test_patterned_item_reports_pattern(self):
        meta = self._run_agent(edge_value=255.0)
        self.assertEqual(meta.get("pattern"), "patterned")

    def test_solid_item_reports_pattern(self):
        meta = self._run_agent(edge_value=0.0)
        self.assertEqual(meta.get("pattern"), "solid")


if __name__ == "__main__":
    unittest.main()
