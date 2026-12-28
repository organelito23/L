# Voz masculina grave para Elio, verificada con mediciones (no se puede escuchar desde la sesión).
# modo "clon": baja poemas de LibriVox en español (dominio público), detecta cuáles son de hombre con un
#   clasificador abierto + tono, toma un tramo limpio como referencia y clona con Qwen3-TTS Base.
# modo "preset": hablantes masculinos de Qwen3-TTS CustomVoice con instrucción de estilo calmado.
import sys, os, json, subprocess, numpy as np, torch, soundfile as sf, librosa
from transformers import pipeline
modo = sys.argv[1]
OUT = "/tmp/salida"; os.makedirs(OUT, exist_ok=True)
TXT = "La gente olvida lo que le dijiste... pero nunca olvida cómo olías. Ese segundo... es tuyo."
gen = pipeline("audio-classification", model="alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech", device=-1)

def medir(path):
    y, sr = librosa.load(path, sr=16000)
    f0, v, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr); f = f0[v]
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=320)[0]; db = 20 * np.log10(rms + 1e-6)
    voz = db > db.max() - 30
    g = {r["label"]: round(r["score"], 3) for r in gen({"raw": y, "sampling_rate": sr})}
    return {"f0_mediana": round(float(np.nanmedian(f)), 1) if len(f) else None, "f0_p90": round(float(np.nanpercentile(f, 90)), 1) if len(f) else None,
            "volumen_desv_db": round(float(db[voz].std()), 2), "pico": round(float(np.abs(y).max()), 3), "genero": g, "dur": round(len(y) / sr, 2)}

res = {}
if modo == "clon":
    import whisper
    base = "https://archive.org/download/spanishpoetry_001_librivox/"
    files = ["a_ti_silva_64kb.mp3", "a_una_nariz_quevedo_64kb.mp3", "ars_silva_64kb.mp3", "delabellezadesuamada_devega_64kb.mp3",
             "nocturno_acuna_krs_64kb.mp3", "redondillas_delacruz_64kb.mp3", "soneto36_garcilasodelavega_64kb.mp3",
             "sonetoderepente_devega_64kb.mp3", "vivo_sin_vivir_en_mi_st_teresa_ll_64kb.mp3", "volveranlasoscurasgolondrinas_becquer_64kb.mp3"]
    cand = []
    for f in files:
        p = f"/tmp/{f}"
        if subprocess.run(["curl", "-sSL", "-m", "120", "-o", p, base + f]).returncode: continue
        w = p.replace(".mp3", ".wav")
        # tramo del segundo 20 al 32 (evita la presentación de LibriVox)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "20", "-t", "12", "-i", p, "-ac", "1", "-ar", "24000", w])
        if not os.path.exists(w): continue
        m = medir(w); m["archivo"] = f; print(f, m, flush=True)
        if m["genero"].get("male", 0) > 0.9 and m["f0_mediana"] and m["f0_mediana"] < 150: cand.append((m["f0_mediana"], w, f))
    res["lectores"] = cand
    asr = whisper.load_model("small", device="cpu")
    from qwen_tts import Qwen3TTSModel
    mdl = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
    for f0, w, f in sorted(cand)[:3]:
        rt = asr.transcribe(w, language="es", fp16=False)["text"].strip()
        k = "clon-" + f.split("_")[0][:12]
        for seed in (11, 23):
            torch.manual_seed(seed)
            wv, sr = mdl.generate_voice_clone(text=TXT, language="Spanish", ref_audio=w, ref_text=rt, max_new_tokens=700)
            o = f"{OUT}/{k}-{seed}.wav"; sf.write(o, np.asarray(wv[0], dtype="float32"), sr)
            m = medir(o); m.update({"ref": f, "ref_texto": rt}); res[f"{k}-{seed}"] = m; print(k, seed, m, flush=True)
        subprocess.run(["cp", w, f"{OUT}/ref-{k}.wav"]); open(f"{OUT}/ref-{k}.txt", "w").write(rt)
else:
    from qwen_tts import Qwen3TTSModel
    mdl = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cpu", dtype=torch.float32)
    ins = ("Hombre adulto con voz grave y calmada. Habla despacio, en voz baja y cercana, casi susurrando, "
           "con elegancia y seguridad, como el narrador de un comercial de perfume de lujo. Nunca grita ni exagera.")
    for spk in ("Uncle_Fu", "Ryan", "Aiden"):
        for seed in (11,):
            torch.manual_seed(seed)
            wv, sr = mdl.generate_custom_voice(text=TXT, language="Spanish", speaker=spk, instruct=ins)
            o = f"{OUT}/preset-{spk}-{seed}.wav"; sf.write(o, np.asarray(wv[0], dtype="float32"), sr)
            m = medir(o); res[f"preset-{spk}-{seed}"] = m; print(spk, seed, m, flush=True)
json.dump(res, open(f"{OUT}/medidas-{modo}.json", "w"), ensure_ascii=False, indent=1, default=str)
