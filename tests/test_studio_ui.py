"""Unit tests for Phase 5 analytics, UI HTML escaping, ETA, and Gradio app construction."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path

import numpy as np

import analytics
import engines
import studio
import studio_ui


class AnalyticsAndUITests(unittest.TestCase):
    def test_audio_metrics_and_waveform_peaks(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, dtype=np.float32)
        wav = 0.5 * np.sin(2 * np.pi * 440 * t)
        m = analytics.compute_audio_metrics(wav, sr)
        self.assertAlmostEqual(m["duration_s"], 1.0, places=2)
        self.assertEqual(m["sample_rate"], sr)
        self.assertGreater(m["spectral_centroid_hz"], 300.0)
        self.assertEqual(m["clipping_pct"], 0.0)

        peaks = analytics.build_waveform_peaks(wav, n_bins=120)
        self.assertEqual(len(peaks), 120)
        self.assertAlmostEqual(max(peaks), 1.0, places=2)

    def test_plots_render_in_dark_and_light_modes(self):
        sr = 16000
        wav = 0.3 * np.sin(2 * np.pi * 220 * np.linspace(0, 1.0, sr, dtype=np.float32))
        emb = np.abs(np.random.RandomState(0).randn(256).astype(np.float32))
        pts = [
            {"kind": "ref", "label": "Ref 1", "embed": emb},
            {"kind": "gen", "label": "Clone #1", "embed": emb * 0.95},
            {"kind": "gen", "label": "Clone #2", "embed": emb * 0.9 + 0.01},
        ]
        for theme in ("dark", "light"):
            f1 = analytics.render_voice_analytics_figure(
                wav, sr, ref_wav=wav, ref_sr=sr, gen_embed=emb, ref_embed=emb, cosine=0.99, theme=theme
            )
            f2 = analytics.render_pipeline_chart({"synthesizer": 0.6, "vocoder": 2.3}, rtf=0.80, theme=theme)
            f3 = analytics.render_embedding_map(pts, theme=theme)
            self.assertEqual(len(f1.axes), 8)  # 6 subplot axes + 2 colorbars
            self.assertGreaterEqual(len(f2.axes), 1)
            self.assertGreaterEqual(len(f3.axes), 1)
            analytics.close_figure(f1)
            analytics.close_figure(f2)
            analytics.close_figure(f3)

    def test_eta_uses_real_benchmark_data(self):
        eta_tts = analytics.estimate_eta("tts", "Hello world this is a short test sentence.")
        eta_fp32 = analytics.estimate_eta("clone", "Hello world this is a short test sentence.", "fast_fp32")
        eta_bf16 = analytics.estimate_eta("clone", "Hello world this is a short test sentence.", "turbo_bf16")
        self.assertIsNotNone(eta_tts)
        self.assertIsNotNone(eta_fp32)
        self.assertIsNotNone(eta_bf16)
        self.assertLess(eta_bf16, eta_fp32)
        self.assertIsNone(analytics.estimate_eta("tts", "   "))

    def test_download_filename_sanitized(self):
        name = analytics.format_download_filename("clone", "fast_fp32", "Hello! World: <script>", 16000)
        self.assertTrue(name.startswith("dhwaj-clone-fast-fp32-"))
        self.assertTrue(name.endswith(".wav"))
        self.assertNotIn("<", name)
        self.assertNotIn(":", name)

    def test_html_escaping_blocks_xss(self):
        evil = '<script>alert(1)</script>" onmouseover="x'
        out1 = studio_ui.render_status_html(evil, "err")
        out2 = studio_ui.render_waveform_player_html("C:/tmp/a.wav", [0.5], evil, evil)
        out3 = studio_ui.render_header_html(evil, evil)
        for html_str in (out1, out2, out3):
            self.assertNotIn("<script>", html_str)
            self.assertIn("&lt;script&gt;", html_str)

    def test_bf16_probe_and_cooperative_cancel(self):
        self.assertIsInstance(engines.bf16_supported(), bool)
        ev = threading.Event()
        ev.set()
        with self.assertRaises(engines.GenerationCancelled):
            engines.generate_with_meta("Cancelled test.", cancel_event=ev)

    def test_studio_build_and_history_cleanup(self):
        app = studio.build()
        self.assertIsNotNone(app)
        wav = np.zeros(1600, dtype=np.float32)
        p = studio._save_temp_wav(wav, 16000, "unit-test-cleanup.wav")
        self.assertTrue(Path(p).is_file())
        hist = [{"label": "test-item", "gen_path": str(p), "ref_path": None}]
        rem, _, _ = studio.delete_history_item("test-item", hist)
        self.assertEqual(rem, [])
        self.assertFalse(Path(p).is_file())


if __name__ == "__main__":
    unittest.main()
