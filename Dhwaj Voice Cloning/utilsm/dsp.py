import numpy as np
import soundfile as sf

def combine_signal(coarse, fine):
    """
    Combine coarse and fine components (both as numpy arrays) into a single waveform.
   
    In many WaveRNN vocoder setups, the model produces two sets of outputs:
      - 'coarse': representing the higher-level (more significant) information
      - 'fine': providing the finer details.
     
    This implementation assumes:
      - Both `coarse` and `fine` are arrays of quantized values in the range [0, 255].
      - The reconstruction is done by treating `coarse` as the high byte and `fine` as the low byte,
        so the raw combined sample is: sample = coarse * 256 + fine.
      - Finally, the value is shifted and normalized to a [-1, 1] floating point range
        (assuming 16-bit audio where the full range is 0 to 65535, with midpoint at 32768).
   
    Adjust the math below if your quantization or scaling differs.
    """
    # Combine: treat coarse as the high part and fine as the low part.
    combined = coarse.astype(np.int32) * 256 + fine.astype(np.int32)
    # Convert to float32 for further processing.
    combined = combined.astype(np.float32)
    # Normalize: shift from [0, 65535] to approximately [-1, 1].
    combined = (combined - 32768) / 32768.0
    return combined

def save_wav(wav, path, sample_rate=22050):
    """
    Save a waveform to a WAV file.
   
    Args:
        wav (np.array): Waveform (1D numpy array).
        path (str): File path to save the WAV.
        sample_rate (int): Sampling rate (default 22050 Hz).
    """
    sf.write(path, wav, sample_rate)

def load_wav(path, sample_rate=22050):
    """
    Load a waveform from a WAV file.
   
    Args:
        path (str): Path to the WAV file.
        sample_rate (int): Desired sampling rate (for checking consistency).
   
    Returns:
        np.array: Loaded waveform.
    """
    wav, sr = sf.read(path)
    if sr != sample_rate:
        raise ValueError(f"Expected sample rate {sample_rate}, but got {sr}")
    return wav