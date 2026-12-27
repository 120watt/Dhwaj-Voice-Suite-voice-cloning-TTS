"""Warm cloning profile. Same seed/script/reference per thread count."""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from engines import generate, clone_models

p=argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a=p.parse_args()
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
enc,syn,voc=clone_models()
text="Hello, welcome to our local artificial intelligence voice studio."
# Warm the imports/JIT and all three models before comparing threading.
generate(text, reference=a.reference, consent=True)
results=[]
for n in [4,1,2,8]:
    torch.set_num_threads(n)
    torch.manual_seed(43)
    np.random.seed(43)
    times={}
    def timed(name,fn):
        def call(*args,**kwargs):
            start=time.perf_counter()
            try:
                return fn(*args,**kwargs)
            finally:
                times[name]=times.get(name,0)+time.perf_counter()-start
        return call
    with patch.object(enc,"preprocess_wav",timed("reference_preprocessing",enc.preprocess_wav)), patch.object(enc,"embed_utterance",timed("speaker_encoder",enc.embed_utterance)), patch.object(syn,"synthesize_spectrograms",timed("synthesizer",syn.synthesize_spectrograms)), patch.object(voc,"infer_waveform",timed("vocoder",voc.infer_waveform)):
        start=time.perf_counter()
        rate,wave=generate(text,reference=a.reference,consent=True)
        total=time.perf_counter()-start
    result={"threads":n,"latency_s":total,"audio_s":len(wave)/rate,"rtf":total/(len(wave)/rate),"stages_s":times}
    results.append(result)
    a.output.write_text(json.dumps(results,indent=2),encoding="utf-8")
    print("PROFILE",json.dumps(result),flush=True)
