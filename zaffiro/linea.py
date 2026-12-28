# Una frase del guion con una voz ya diseñada (clon desde zaffiro/v2/ref-<voz>.wav). Whisper revisa y reintenta.
import sys, re, json, difflib, numpy as np, torch, soundfile as sf, whisper
from qwen_tts import Qwen3TTSModel
k, i = sys.argv[1], int(sys.argv[2])
lineas = [l.strip() for l in open("zaffiro/guion.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
l = lineas[i]
ref_txt = "Hay aromas que se quedan en la memoria mucho tiempo después de que la persona se fue."
norm = lambda s: re.sub(r"[^a-záéíóúñü ]", "", s.lower()).split()
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
asr = whisper.load_model("small", device="cpu")
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
best = None
for seed in (11, 23, 37):
    torch.manual_seed(seed)
    w, sr = m.generate_voice_clone(text=l, language="Spanish", ref_audio=f"zaffiro/v2/ref-{k}.wav", ref_text=ref_txt, max_new_tokens=500)
    a = np.asarray(w[0], dtype="float32"); sf.write("/tmp/x.wav", a, sr)
    s = sim(l, asr.transcribe("/tmp/x.wav", language="es", fp16=False)["text"])
    print(seed, round(s, 3), flush=True)
    if best is None or s > best[0]: best = (s, a)
    if s >= 0.93: break
import os; os.makedirs("/tmp/salida", exist_ok=True)
sf.write(f"/tmp/salida/{k}-{i:02d}.wav", best[1], sr)
json.dump({"sim": best[0]}, open(f"/tmp/salida/{k}-{i:02d}.json", "w"))
