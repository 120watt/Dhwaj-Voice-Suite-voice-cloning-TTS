import sys
import torch
import soundfile as sf
from engines import generate, speech_model, clone_models
torch.set_num_threads(4)
for i, options in enumerate([{},dict(reference=sys.argv[1],consent=True),dict(pitch=1,speed=1.1)]):
    rate, wave = generate("Hello, this is a test.", **options)
    sf.write(f"studio-test-{i}.wav",wave,rate)
    print("PASS",i,rate,len(wave)/rate)
assert speech_model.cache_info().hits == 1 and clone_models.cache_info().misses == 1
