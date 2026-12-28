# Voz Zaffiro v2 (Qwen3-TTS, Apache-2.0). Paso "muestras": 3 voces diseñadas dicen el gancho.
# Paso "completo": cada voz se clona y dice el guion entero, frase por frase; Whisper revisa cada frase.
import gc, os, sys, json, re, difflib, numpy as np, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel
OUT = "/tmp/salida"; os.makedirs(OUT, exist_ok=True)
paso = sys.argv[1]
lineas = [l.strip() for l in open("zaffiro/guion.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
VOCES = {
 "a-seductor": "Hombre latino de unos 30 años, voz grave y aterciopelada, seductora y segura, con una sonrisa en la voz. Habla pausado y cercano, casi al oído, y baja a un susurro íntimo al final de las frases, como un galán de radio nocturna. Acento latino neutro.",
 "b-carismatico": "Narrador masculino de videos virales en español, voz clara y brillante con un toque nasal, muy carismático y pícaro, ritmo marcado y entonación juguetona que sube y baja con seguridad, como un locutor clásico de internet pero más humano, cálido y seductor. Acento latino neutro.",
 "c-misterioso": "Hombre de unos 40 años, voz profunda, un poco ronca y muy elegante, misteriosa y seductora. Habla despacio, con dramatismo y pausas largas, como el tráiler de un perfume de lujo. Acento latino neutro.",
}
gancho = " ".join(lineas[:2])
ref_txt = "Hay aromas que se quedan en la memoria mucho tiempo después de que la persona se fue."
if paso == "muestras":
    d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
    for k, desc in VOCES.items():
        torch.manual_seed(5)
        w, sr = d.generate_voice_design(text=ref_txt, language="Spanish", instruct=desc, max_new_tokens=600)
        sf.write(f"{OUT}/ref-{k}.wav", np.asarray(w[0], dtype="float32"), sr)
        torch.manual_seed(5)
        w, sr = d.generate_voice_design(text=gancho + " Ese segundo... es tuyo.", language="Spanish", instruct=desc, max_new_tokens=900)
        sf.write(f"{OUT}/muestra-{k}.wav", np.asarray(w[0], dtype="float32"), sr); print(k, "ok", flush=True)
    sys.exit()
import whisper
norm = lambda s: re.sub(r"[^a-záéíóúñü ]", "", s.lower()).split()
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()
asr = whisper.load_model("small", device="cpu")
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.bfloat16)
info = {}
for k in VOCES:
    ref = f"zaffiro/v2/ref-{k}.wav"
    info[k] = []
    for i, l in enumerate(lineas):
        best = None
        for seed in (11, 23, 37):
            torch.manual_seed(seed)
            w, sr = m.generate_voice_clone(text=l, language="Spanish", ref_audio=ref, ref_text=ref_txt, max_new_tokens=500)
            a = np.asarray(w[0], dtype="float32"); p = f"{OUT}/{k}-{i:02d}.wav"; sf.write(p, a, sr)
            t = asr.transcribe(p, language="es", fp16=False)
            s = sim(l, t["text"])
            if best is None or s > best[0]: best = (s, a, seed, t["text"])
            print(k, i, seed, round(s, 3), t["text"], flush=True)
            if s >= 0.93: break
        s, a, seed, txt = best
        sf.write(f"{OUT}/{k}-{i:02d}.wav", a, sr)
        info[k].append({"i": i, "texto": l, "oido": txt, "sim": round(s, 3), "seed": seed, "dur": round(len(a) / sr, 3)})
    json.dump(info, open(f"{OUT}/voz-{k}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("listo")
