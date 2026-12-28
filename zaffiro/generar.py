# Voz del video de prueba de Zaffiro: Qwen3-TTS (Apache-2.0) diseña una voz elegante y la clona frase por frase.
# Whisper revisa cada frase; si no dice lo que debía, la repite con otra semilla. Respaldo: edge-tts Gonzalo.
import gc, os, json, re, difflib, asyncio, numpy as np, torch, soundfile as sf, whisper
from qwen_tts import Qwen3TTSModel
OUT = "/tmp/salida"; os.makedirs(OUT, exist_ok=True)
lineas = [l.strip() for l in open("zaffiro/guion.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
norm = lambda s: re.sub(r"[^a-záéíóúñü ]", "", s.lower()).split()
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()

# Respaldo rápido con edge-tts (voz colombiana de Microsoft).
import edge_tts
async def edge():
    for i, l in enumerate(lineas):
        await edge_tts.Communicate(l, "es-CO-GonzaloNeural", rate="-10%", pitch="-6Hz").save(f"{OUT}/edge-{i:02d}.mp3")
try: asyncio.run(edge()); print("edge ok", flush=True)
except Exception as e: print("edge falló", e)

desc = ("Hombre colombiano de unos 35 años, voz grave, aterciopelada y muy elegante, acento colombiano neutro y suave. "
        "Habla despacio, seguro y cálido, con un toque seductor y misterioso, como el locutor de un comercial de perfume de lujo. "
        "Pausas respiradas, tono íntimo, nunca grita.")
ref_txt = "Hay aromas que se quedan en la memoria mucho tiempo después de que la persona se fue."
d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
torch.manual_seed(5)
w, sr = d.generate_voice_design(text=ref_txt, language="Spanish", instruct=desc, max_new_tokens=600)
sf.write(f"{OUT}/ref.wav", np.asarray(w[0], dtype="float32"), sr); print("ref ok", flush=True)
del d; gc.collect()

asr = whisper.load_model("small", device="cpu")
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.bfloat16)
info = []
for i, l in enumerate(lineas):
    best = None
    for seed in (11, 23, 37):
        torch.manual_seed(seed)
        w, sr = m.generate_voice_clone(text=l, language="Spanish", ref_audio=f"{OUT}/ref.wav", ref_text=ref_txt, max_new_tokens=500)
        a = np.asarray(w[0], dtype="float32"); p = f"{OUT}/linea-{i:02d}.wav"; sf.write(p, a, sr)
        t = asr.transcribe(p, language="es", fp16=False, word_timestamps=True)
        s = sim(l, t["text"])
        words = [{"w": x["word"].strip(), "s": round(x["start"], 3), "e": round(x["end"], 3)} for seg in t["segments"] for x in seg.get("words", [])]
        if best is None or s > best[0]: best = (s, a, seed, t["text"], words)
        print(i, seed, round(s, 3), t["text"], flush=True)
        if s >= 0.93: break
    s, a, seed, txt, words = best
    sf.write(f"{OUT}/linea-{i:02d}.wav", a, sr)
    info.append({"i": i, "texto": l, "oido": txt, "sim": round(s, 3), "seed": seed, "dur": round(len(a) / sr, 3), "palabras": words})
json.dump({"sr": sr, "lineas": info}, open(f"{OUT}/voz.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("listo")
