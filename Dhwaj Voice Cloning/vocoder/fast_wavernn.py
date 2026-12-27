"""Accelerated TorchScript runner for CorentinJ / fatchord WaveRNN (CPU).

Preserves the exact pretrained WaveRNN weights and autoregressive math while:
1. Precomputing all static conditioning projections (mel, a1, a2, a3, a4) in
   vectorized GEMMs outside the sample loop.
2. Eliminating per-sample Python / nn.Module / Categorical object overhead via
   TorchScript compilation and inverse-CDF sampling.
3. Using smaller fold sizes (default target=3000, overlap=400) so batch size is
   larger and fewer sequential steps execute on multi-core CPUs.

Supports two compiled backends:
- "fast_fp32": exact FP32 math (logits max_abs_diff ~7.6e-5 vs upstream).
- "turbo_bf16": BF16 recurrent/hidden matmuls with FP32 output logits (faster
  on AVX-512 BF16 CPUs such as Zen 5; slightly softer energy >4 kHz).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from vocoder import hparams as hp
from vocoder.audio import decode_mu_law, de_emphasis


class _FastWaveRNNCore(torch.nn.Module):
    def __init__(self, model: torch.nn.Module, dtype: torch.dtype, fp32_fc3: bool):
        super().__init__()
        self.rnn_dims = int(model.rnn_dims)
        self.aux_dims = int(model.aux_dims)
        self.n_classes = int(model.n_classes)
        self.fp32_fc3 = bool(fp32_fc3)

        with torch.no_grad():
            def reg(name: str, tensor: torch.Tensor, target_dtype: torch.dtype = dtype):
                self.register_buffer(name, tensor.contiguous().detach().to(target_dtype))

            reg("w_I_x", model.I.weight[:, 0:1].t())
            reg("w_I_ma", model.I.weight[:, 1:].t())
            reg("b_I", model.I.bias)

            reg("w_ih1", model.rnn1.weight_ih_l0)
            reg("w_hh1", model.rnn1.weight_hh_l0)
            reg("b_ih1", model.rnn1.bias_ih_l0)
            reg("b_hh1", model.rnn1.bias_hh_l0)

            reg("w_ih2_x", model.rnn2.weight_ih_l0[:, :self.rnn_dims].t())
            reg("w_ih2_a", model.rnn2.weight_ih_l0[:, self.rnn_dims:].t())
            reg("w_hh2", model.rnn2.weight_hh_l0.t())
            reg("b_ih2", model.rnn2.bias_ih_l0)
            reg("b_hh2", model.rnn2.bias_hh_l0)

            reg("w_fc1_x", model.fc1.weight[:, :self.rnn_dims].t())
            reg("w_fc1_a", model.fc1.weight[:, self.rnn_dims:].t())
            reg("b_fc1", model.fc1.bias)

            reg("w_fc2_x", model.fc2.weight[:, :self.rnn_dims].t())
            reg("w_fc2_a", model.fc2.weight[:, self.rnn_dims:].t())
            reg("b_fc2", model.fc2.bias)

            fc3_dtype = torch.float32 if self.fp32_fc3 else dtype
            reg("w_fc3", model.fc3.weight.t(), fc3_dtype)
            reg("b_fc3", model.fc3.bias, fc3_dtype)

    def forward(self, mels: torch.Tensor, aux: torch.Tensor, rand_u: torch.Tensor) -> torch.Tensor:
        b_size = mels.size(0)
        seq_len = mels.size(1)
        d = self.aux_dims
        r_dim = self.rnn_dims

        a1 = aux[:, :, :d]
        a2 = aux[:, :, d:2 * d]
        a3 = aux[:, :, 2 * d:3 * d]
        a4 = aux[:, :, 3 * d:4 * d]

        ma_proj = (torch.matmul(torch.cat([mels, a1], dim=2), self.w_I_ma) + self.b_I).transpose(0, 1).contiguous()
        a2_proj = (torch.matmul(a2, self.w_ih2_a) + self.b_ih2).transpose(0, 1).contiguous()
        a3_proj = (torch.matmul(a3, self.w_fc1_a) + self.b_fc1).transpose(0, 1).contiguous()
        a4_proj = (torch.matmul(a4, self.w_fc2_a) + self.b_fc2).transpose(0, 1).contiguous()
        ru_t = rand_u.transpose(0, 1).contiguous()

        h1 = torch.zeros(b_size, r_dim, dtype=mels.dtype, device=mels.device)
        h2 = torch.zeros(b_size, r_dim, dtype=mels.dtype, device=mels.device)
        x = torch.zeros(b_size, 1, dtype=mels.dtype, device=mels.device)
        out = torch.empty(seq_len, b_size, dtype=torch.float32, device=mels.device)
        scale = 2.0 / float(self.n_classes - 1)

        for i in range(seq_len):
            xi = x * self.w_I_x + ma_proj[i]
            h1 = torch.gru_cell(xi, h1, self.w_ih1, self.w_hh1, self.b_ih1, self.b_hh1)
            xi = xi + h1

            g_ih = torch.addmm(a2_proj[i], xi, self.w_ih2_x)
            g_hh = torch.addmm(self.b_hh2, h2, self.w_hh2)
            r = torch.sigmoid(g_ih[:, :r_dim] + g_hh[:, :r_dim])
            z = torch.sigmoid(g_ih[:, r_dim:2 * r_dim] + g_hh[:, r_dim:2 * r_dim])
            n = torch.tanh(g_ih[:, 2 * r_dim:] + r * g_hh[:, 2 * r_dim:])
            h2 = (1.0 - z) * n + z * h2

            xi = xi + h2
            xi = F.relu(torch.addmm(a3_proj[i], xi, self.w_fc1_x))
            xi = F.relu(torch.addmm(a4_proj[i], xi, self.w_fc2_x))
            if self.fp32_fc3:
                logits = torch.addmm(self.b_fc3, xi.float(), self.w_fc3)
            else:
                logits = torch.addmm(self.b_fc3, xi, self.w_fc3).float()

            probs = F.softmax(logits, dim=1)
            cdf = torch.cumsum(probs, dim=1)
            idx = torch.sum(cdf < ru_t[i].unsqueeze(1), dim=1)
            idx = torch.clamp(idx, 0, self.n_classes - 1)
            sample = idx.float() * scale - 1.0
            out[i] = sample
            x = sample.to(mels.dtype).unsqueeze(1)

        return out.transpose(0, 1).contiguous()


_COMPILED_CACHE: dict[tuple[int, str], tuple[torch.jit.ScriptModule, torch.dtype]] = {}


def clear_compiled_cache() -> None:
    _COMPILED_CACHE.clear()


def _get_runner(model: torch.nn.Module, backend: str) -> tuple[torch.jit.ScriptModule, torch.dtype]:
    if getattr(model, "mode", None) != "RAW":
        raise ValueError(f"FastWaveRNN supports RAW mode only; got {getattr(model, 'mode', None)!r}.")
    key = (id(model), backend)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    if backend == "fast_fp32":
        dtype = torch.float32
        fp32_fc3 = False
    elif backend == "turbo_bf16":
        dtype = torch.bfloat16
        fp32_fc3 = True
    else:
        raise ValueError(f"Unknown fast WaveRNN backend: {backend!r}")

    core = _FastWaveRNNCore(model, dtype=dtype, fp32_fc3=fp32_fc3).eval()
    scripted = torch.jit.script(core)
    _COMPILED_CACHE[key] = (scripted, dtype)
    return scripted, dtype


def infer_waveform_fast(
    model: torch.nn.Module,
    mel: np.ndarray,
    backend: str = "fast_fp32",
    normalize: bool = True,
    target: int = 3000,
    overlap: int = 400,
) -> np.ndarray:
    """Synthesize waveform from a mel spectrogram using the compiled WaveRNN backend."""
    if model is None:
        raise RuntimeError("Please load Wave-RNN in memory before using it.")
    if mel.ndim != 2 or mel.shape[1] < 2:
        raise ValueError("Invalid mel spectrogram produced by synthesizer.")

    scripted, dtype = _get_runner(model, backend)
    model.eval()
    if normalize:
        mel = mel / hp.mel_max_abs_value

    with torch.inference_mode():
        m = torch.from_numpy(np.ascontiguousarray(mel[None, ...], dtype=np.float32))
        wave_len = (m.size(-1) - 1) * model.hop_length
        m = model.pad_tensor(m.transpose(1, 2), pad=model.pad, side="both")
        m, aux = model.upsample(m.transpose(1, 2))
        m = model.fold_with_overlap(m, target, overlap).to(dtype).contiguous()
        aux = model.fold_with_overlap(aux, target, overlap).to(dtype).contiguous()
        rand_u = torch.rand(m.size(0), m.size(1), dtype=torch.float32)
        output = scripted(m, aux, rand_u).cpu().numpy().astype(np.float64)

    output = model.xfade_and_unfold(output, target, overlap)
    if hp.mu_law:
        output = decode_mu_law(output, model.n_classes, False)
    if hp.apply_preemphasis:
        output = de_emphasis(output)

    output = output[:wave_len]
    fade_len = min(20 * model.hop_length, len(output))
    if fade_len > 0:
        output[-fade_len:] *= np.linspace(1, 0, fade_len)
    return np.asarray(output, dtype=np.float32)
