"""Automated regression tests for Dhwaj Voice Studio (Phase 4A & 4B).

Fast unit tests run with no checkpoints required. Integration tests run when
DHWAJ_TEST_REF points to an existing local reference WAV (and models exist).
"""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import audio_utils
import engines
import voices


class AudioUtilsTests(unittest.TestCase):
    def test_normalize_text_typography_and_percent(self):
        raw = "  \u201cHello\u2014world!\u201d   It\u2019s 99.5% done\u2026   "
        cleaned = audio_utils.normalize_text(raw)
        self.assertEqual(cleaned, '"Hello, world!" It\'s 99.5 percent done.')

    def test_split_text_chunks_preserves_abbreviations_and_paragraphs(self):
        text = (
            "Dr. Smith went to the U.S. yesterday. He spoke calmly!\n\n"
            "This is the second paragraph. It also has two short sentences."
        )
        chunks = audio_utils.split_text_chunks(text, max_chars=200)
        self.assertEqual(len(chunks), 2)
        self.assertIn("Dr. Smith", chunks[0][0])
        self.assertAlmostEqual(chunks[0][1], 0.44, places=2)
        self.assertEqual(chunks[1][1], 0.0)

    def test_split_long_sentence_hard_limit(self):
        long_sent = "word " * 120
        chunks = audio_utils.split_text_chunks(long_sent, max_chars=100)
        self.assertGreater(len(chunks), 4)
        for text, _ in chunks:
            self.assertLessEqual(len(text), 100)

    def test_trim_silence_edges_handles_silence_and_speech(self):
        sr = 16000
        silence = np.zeros(sr, dtype=np.float32)
        self.assertEqual(len(audio_utils.trim_silence_edges(silence, sr)), sr)

        t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
        tone = 0.5 * np.sin(2 * np.pi * 440 * t)
        padded = np.concatenate([np.zeros(sr // 2, dtype=np.float32), tone, np.zeros(sr // 2, dtype=np.float32)])
        trimmed = audio_utils.trim_silence_edges(padded, sr, pad_ms=20.0)
        self.assertLess(len(trimmed), len(padded) * 0.7)
        self.assertGreater(len(trimmed), len(tone))

    def test_join_chunks_with_pauses_adds_silence(self):
        sr = 16000
        a = np.ones(1600, dtype=np.float32) * 0.5
        b = np.ones(1600, dtype=np.float32) * 0.5
        joined = audio_utils.join_chunks_with_pauses([(a, 0.25), (b, 0.0)], sr, fade_ms=5.0)
        self.assertEqual(len(joined), 1600 + 4000 + 1600)
        self.assertEqual(float(np.max(np.abs(joined[1600:5600]))), 0.0)

    def test_analyze_and_preprocess_reference(self):
        sr = 16000
        t = np.linspace(0, 2.0, 2 * sr, dtype=np.float32)
        clipped = np.clip(2.0 * np.sin(2 * np.pi * 220 * t) + 0.1, -1.0, 1.0)
        info = audio_utils.analyze_reference(clipped, sr)
        self.assertGreater(info["clipping_pct"], 0.5)
        self.assertTrue(any("Clipping" in w for w in info["warnings"]))
        self.assertTrue(any("Short" in w for w in info["warnings"]))

        cleaned = audio_utils.preprocess_reference(clipped, sr, cleanup=True)
        self.assertLess(abs(float(np.mean(cleaned))), 0.01)
        self.assertLessEqual(float(np.max(np.abs(cleaned))), 0.96)

    def test_apply_effects_volume_and_headroom(self):
        sr = 16000
        t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
        tone = 0.5 * np.sin(2 * np.pi * 300 * t)
        loud = audio_utils.apply_effects(tone, sr, volume_db=6.0, normalize_peak=True)
        self.assertLessEqual(float(np.max(np.abs(loud))), 0.951)
        self.assertTrue(np.isfinite(loud).all())
        # Micro fade-in starts near zero
        self.assertLess(abs(float(loud[0])), 0.05)


class VoicesAndValidationTests(unittest.TestCase):
    def test_resolve_voice_name_with_suffix(self):
        self.assertEqual(
            voices.resolve_voice_name(f"{voices.VALIDATED_DEFAULT}{voices.CACHED_SUFFIX}"),
            voices.VALIDATED_DEFAULT,
        )
        with self.assertRaises(ValueError):
            voices.resolve_voice_name("Not A Real Voice")

    def test_empty_and_oversized_text_rejected(self):
        with self.assertRaises(ValueError):
            engines.generate("   ")
        with self.assertRaises(ValueError):
            engines.generate("a" * (audio_utils.MAX_TEXT_CHARS + 1))

    def test_invalid_voice_and_backend_rejected(self):
        with self.assertRaises(ValueError):
            engines.generate("Hello", voice="Nonexistent Voice")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            sf.write(tmp, np.zeros(16000 * 2, dtype=np.float32), 16000)
            with self.assertRaises(ValueError):
                engines.generate("Hello", reference=tmp, consent=True, vocoder_backend="bogus")
        finally:
            tmp.unlink(missing_ok=True)

    def test_invalid_numeric_controls_rejected(self):
        with self.assertRaises(ValueError):
            engines.generate("Hello", pitch=12)
        with self.assertRaises(ValueError):
            engines.generate("Hello", speed=4.0)
        with self.assertRaises(ValueError):
            engines.generate("Hello", volume_db=20.0)

    def test_consent_required_for_cloning(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp = Path(tf.name)
        try:
            sf.write(tmp, np.ones(16000 * 2, dtype=np.float32) * 0.2, 16000)
            with self.assertRaises(ValueError):
                engines.generate("Hello", reference=tmp, consent=False)
        finally:
            tmp.unlink(missing_ok=True)

    def test_invalid_reference_files_rejected(self):
        with self.assertRaises(ValueError):
            engines.generate("Hello", reference="definitely-missing-file.wav", consent=True)

        # Too short (<1s)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            short_p = Path(tf.name)
        # Silent (2s zeros)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            silent_p = Path(tf.name)
        # Corrupt non-audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            corrupt_p = Path(tf.name)
        try:
            sf.write(short_p, np.ones(8000, dtype=np.float32) * 0.2, 16000)
            sf.write(silent_p, np.zeros(32000, dtype=np.float32), 16000)
            corrupt_p.write_bytes(b"not a valid wav header")
            for bad in (short_p, silent_p, corrupt_p):
                with self.assertRaises(ValueError):
                    engines.generate("Hello", reference=bad, consent=True)
        finally:
            for p in (short_p, silent_p, corrupt_p):
                p.unlink(missing_ok=True)


@unittest.skipUnless(os.getenv("DHWAJ_TEST_REF"), "Set DHWAJ_TEST_REF to run integration tests.")
class EngineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        cls.ref = Path(os.environ["DHWAJ_TEST_REF"])

    def test_fast_wavernn_numerical_equivalence(self):
        import torch
        import torch.nn.functional as F
        from vocoder.fast_wavernn import _FastWaveRNNCore

        _, _, voc = engines.clone_models()
        model = voc._model
        model.eval()
        core = _FastWaveRNNCore(model, dtype=torch.float32, fp32_fc3=False).eval()

        torch.manual_seed(0)
        with torch.no_grad():
            B = 3
            d = model.aux_dims
            rnn1 = model.get_gru_cell(model.rnn1)
            rnn2 = model.get_gru_cell(model.rnn2)
            h1_ref = torch.zeros(B, model.rnn_dims)
            h2_ref = torch.zeros(B, model.rnn_dims)
            h1_f = torch.zeros(B, model.rnn_dims)
            h2_f = torch.zeros(B, model.rnn_dims)
            x = torch.zeros(B, 1)
            m_seq = torch.randn(B, 4, 80) * 0.2
            a_seq = torch.randn(B, 4, 4 * d) * 0.2
            for i in range(4):
                mt = m_seq[:, i, :]
                a1, a2, a3, a4 = a_seq[:, i, :d], a_seq[:, i, d:2*d], a_seq[:, i, 2*d:3*d], a_seq[:, i, 3*d:4*d]
                xr = model.I(torch.cat([x, mt, a1], dim=1))
                h1_ref = rnn1(xr, h1_ref)
                xr = xr + h1_ref
                h2_ref = rnn2(torch.cat([xr, a2], dim=1), h2_ref)
                xr = xr + h2_ref
                xr = F.relu(model.fc1(torch.cat([xr, a3], dim=1)))
                xr = F.relu(model.fc2(torch.cat([xr, a4], dim=1)))
                logits_ref = model.fc3(xr)

                ma_p = torch.matmul(torch.cat([mt, a1], dim=1), core.w_I_ma) + core.b_I
                a2_p = torch.matmul(a2, core.w_ih2_a) + core.b_ih2
                a3_p = torch.matmul(a3, core.w_fc1_a) + core.b_fc1
                a4_p = torch.matmul(a4, core.w_fc2_a) + core.b_fc2
                xi = x * core.w_I_x + ma_p
                h1_f = torch.gru_cell(xi, h1_f, core.w_ih1, core.w_hh1, core.b_ih1, core.b_hh1)
                xi = xi + h1_f
                g_ih = torch.addmm(a2_p, xi, core.w_ih2_x)
                g_hh = torch.addmm(core.b_hh2, h2_f, core.w_hh2)
                r_dim = model.rnn_dims
                r = torch.sigmoid(g_ih[:, :r_dim] + g_hh[:, :r_dim])
                z = torch.sigmoid(g_ih[:, r_dim:2*r_dim] + g_hh[:, r_dim:2*r_dim])
                n = torch.tanh(g_ih[:, 2*r_dim:] + r * g_hh[:, 2*r_dim:])
                h2_f = (1.0 - z) * n + z * h2_f
                xi = xi + h2_f
                xi = F.relu(torch.addmm(a3_p, xi, core.w_fc1_x))
                xi = F.relu(torch.addmm(a4_p, xi, core.w_fc2_x))
                logits_f = torch.addmm(core.b_fc3, xi, core.w_fc3)

                max_diff = float(torch.max(torch.abs(logits_ref - logits_f)))
                self.assertLess(max_diff, 5e-4)
                x = torch.rand(B, 1) * 2 - 1

    def test_tts_clone_chunking_and_embedding_cache(self):
        engines.clear_embedding_cache()
        sr_tts, wav_tts, meta_tts = engines.generate_with_meta("Hello from Dhwaj Studio.")
        self.assertGreater(len(wav_tts) / sr_tts, 0.5)
        self.assertTrue(np.isfinite(wav_tts).all())
        self.assertEqual(meta_tts["mode"], "tts")

        # First clone misses embedding cache; second hits it.
        sr1, w1, m1 = engines.generate_with_meta(
            "Testing cached reference embedding.", reference=self.ref, consent=True
        )
        sr2, w2, m2 = engines.generate_with_meta(
            "Second cloned sentence. With two short parts!\n\nAnd a new paragraph.",
            reference=self.ref,
            consent=True,
        )
        self.assertFalse(m1["embedding_cache_hit"])
        self.assertTrue(m2["embedding_cache_hit"])
        self.assertGreaterEqual(m2["chunks"], 2)
        self.assertTrue(np.isfinite(w1).all() and np.isfinite(w2).all())
        self.assertGreater(len(w2) / sr2, 1.5)

        # Verify eval() mode persisted after inference
        _, syn, voc = engines.clone_models()
        self.assertFalse(syn._model.training)
        self.assertFalse(voc._model.training)

    def test_stereo_resampling_and_exception_recovery(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            stereo_p = Path(tf.name)
        try:
            data, sr = sf.read(self.ref, dtype="float32", always_2d=True)
            stereo = np.repeat(data[:, :1], 2, axis=1)
            sf.write(stereo_p, stereo, sr)
            # Trigger a validation failure first, then verify recovery succeeds.
            with self.assertRaises(ValueError):
                engines.generate("   ", reference=stereo_p, consent=True)
            rate, wav = engines.generate("Recovery test.", reference=stereo_p, consent=True)
            self.assertGreater(len(wav) / rate, 0.5)
        finally:
            stereo_p.unlink(missing_ok=True)

    def test_concurrent_calls_are_serialized_safely(self):
        results = []
        errors = []

        def worker(idx):
            try:
                rate, wav = engines.generate(f"Concurrent check {idx}.")
                results.append((rate, len(wav)))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)


if __name__ == "__main__":
    unittest.main()
