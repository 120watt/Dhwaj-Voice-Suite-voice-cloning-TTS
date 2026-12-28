import base64
import io
import unittest
import wave

from webstudio import reference


def encoded(seconds, sample=b"\x80\x10"):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        f.writeframes(sample * int(seconds * 24000))
    return base64.b64encode(buf.getvalue()).decode()


class BrowserAudio(unittest.TestCase):
    def test_duration(self):
        for duration in (1, 3.5, 60):
            raw, info = reference(encoded(duration))
            self.assertEqual(raw[:4], b"RIFF")
            self.assertEqual(info["duration_s"], duration)

    def test_invalid(self):
        for data in ("!", "QUJD", encoded(.5), encoded(61), encoded(2, bytes(2))):
            with self.assertRaises(ValueError):
                reference(data)
