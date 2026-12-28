import base64
import io
import unittest
import wave
from unittest.mock import Mock, patch

import numpy as np

import studio_analysis as sa


class Analysis(unittest.TestCase):
    def setUp(self):
        self.x = np.sin(np.arange(32000) * 0.08).astype("float32") * .35
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            f.writeframes((self.x * 32767).astype("<i2").tobytes())
        self.data = sa.Chart(wav=base64.b64encode(buf.getvalue()).decode(), dark=False,
                             stages={"effects": .02, "tts_synthesis": .34}, rtf=.18)

    def test_tts(self):
        result = sa.charts(self.data)
        self.assertIsNone(result["space"])
        self.assertTrue(result["spectrum"].startswith("iVBOR"))
        self.assertEqual(sa.measure(self.x, 16000, None)["metrics"]["duration_s"], 2)

    def test_comparison(self):
        enc = Mock()
        enc.preprocess_wav.return_value = self.x
        vectors = np.eye(3, 256, dtype=np.float32)
        enc.embed_utterance.side_effect = [vectors[0], vectors[0]*3+vectors[1]*4]
        with patch.object(sa.engines, "clone_models", return_value=(enc, None, None)):
            info = sa.measure(self.x, 16000, (self.x, 16000))
        self.assertAlmostEqual(info["cosine"], .6)
        self.data.dark = True
        self.data.ref = self.data.wav
        self.data.original, self.data.generated = info["ref"], info["gen"]
        self.data.points = [dict(kind="gen" if i else "ref", embed=v.tolist())
                            for i, v in enumerate(vectors)]
        for chart in sa.charts(self.data).values():
            self.assertTrue(chart.startswith("iVBOR"))
        self.assertFalse(sa.analytics.plt.get_fignums())
