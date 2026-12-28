# Paso "elegir": busca hablantes hombres colombianos (dataset de Google, OpenSLR 72, CC BY-SA 4.0),
# arma una referencia de ~10 s por hablante, clona el gancho y mide tono, ritmo y género. Guarda la mejor.
# Paso "frase N": dice la frase N del guion con la referencia elegida.
import sys, os, re, json, glob, subprocess, difflib, numpy as np, torch, soundfile as sf, librosa
OUT = "/tmp/salida"; os.makedirs(OUT, exist_ok=True)
modo = sys.argv[1]
lineas = [l.strip() for l in open("zaffiro/guion.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
norm = lambda s: re.sub(r"[^a-záéíóúñü ]", "", s.lower()).split()
sim = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()

def medir(path, texto=None):
    y, sr = librosa.load(path, sr=16000)
    yt, _ = librosa.effects.trim(y, top_db=35)
    f0, v, _ = librosa.pyin(yt, fmin=60, fmax=400, sr=sr); f = f0[v]
    rms = librosa.feature.rms(y=yt, frame_length=1024, hop_length=320)[0]; db = 20 * np.log10(rms + 1e-6)
    m = {"f0_mediana": round(float(np.nanmedian(f)), 1), "f0_p90": round(float(np.nanpercentile(f, 90)), 1),
         "volumen_desv_db": round(float(db[db > db.max() - 30].std()), 2), "pico": round(float(np.abs(y).max()), 3), "dur": round(len(yt) / sr, 2)}
    if texto: m["ppm"] = round(len(texto.split()) / (len(yt) / sr) * 60)
    return m

if modo == "elegir":
    from transformers import pipeline
    gen = pipeline("audio-classification", model="alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech", device=-1)
    subprocess.run("curl -sSL -m 900 -o /tmp/co.zip https://www.openslr.org/resources/72/es_co_male.zip && mkdir -p /tmp/co && cd /tmp/co && unzip -q /tmp/co.zip", shell=True, check=True)
    idx = {}
    for tsv in glob.glob("/tmp/co/**/line_index.tsv", recursive=True):
        for ln in open(tsv, encoding="utf-8"):
            a = ln.rstrip("\n").split("\t")
            if len(a) >= 2: idx[a[0]] = a[-1]
    wavs = {os.path.basename(p)[:-4]: p for p in glob.glob("/tmp/co/**/*.wav", recursive=True)}
    spk = {}
    for k in sorted(wavs):
        if k in idx: spk.setdefault("_".join(k.split("_")[:2]), []).append(k)
    print("hablantes", len(spk), flush=True)
    cands = []
    for s, ks in sorted(spk.items(), key=lambda x: -len(x[1]))[:40]:
        parts, txt, dur = [], [], 0
        for k in ks:
            y, sr = librosa.load(wavs[k], sr=24000); y, _ = librosa.effects.trim(y, top_db=30)
            parts += [y, np.zeros(int(0.35 * sr))]; txt.append(idx[k]); dur += len(y) / sr
            if dur > 9: break
        if dur < 6: continue
        ref = f"/tmp/ref-{s}.wav"; sf.write(ref, np.concatenate(parts), 24000)
        m = medir(ref, " ".join(txt)); g = gen(ref)
        m["hombre"] = round(next(r["score"] for r in g if r["label"] == "male"), 3); m["hablante"] = s; m["texto"] = " ".join(txt)
        print(s, m, flush=True)
        if m["hombre"] > 0.95 and 102 <= m["f0_mediana"] <= 128 and m["volumen_desv_db"] < 9 and m["ppm"] >= 135: cands.append((abs(m["f0_mediana"] - 115), ref, m))
    cands.sort(key=lambda x: x[0])
    from qwen_tts import Qwen3TTSModel
    mdl = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
    TXT = " ".join(lineas[:2])
    res = []
    for _, ref, m in cands[:4]:
        torch.manual_seed(11)
        w, sr = mdl.generate_voice_clone(text=TXT, language="Spanish", ref_audio=ref, ref_text=m["texto"], max_new_tokens=600)
        o = f"{OUT}/prueba-{m['hablante']}.wav"; sf.write(o, np.asarray(w[0], dtype="float32"), sr)
        mm = medir(o, TXT); mm["hombre"] = round(next(r["score"] for r in gen(o) if r["label"] == "male"), 3)
        ok = mm["hombre"] > 0.95 and 100 <= mm["f0_mediana"] <= 130 and mm["ppm"] >= 130 and mm["volumen_desv_db"] < 9.5
        res.append({"ref": m, "clon": mm, "pasa": ok}); print("clon", m["hablante"], mm, ok, flush=True)
        subprocess.run(["cp", ref, f"{OUT}/ref-{m['hablante']}.wav"])
    buenos = [r for r in res if r["pasa"]]
    buenos.sort(key=lambda r: abs(r["clon"]["f0_mediana"] - 115) + abs(r["clon"]["ppm"] - 150) / 10)
    if buenos:
        b = buenos[0]["ref"]; subprocess.run(["cp", f"{OUT}/ref-{b['hablante']}.wav", f"{OUT}/elegida.wav"])
        open(f"{OUT}/elegida.txt", "w", encoding="utf-8").write(b["texto"])
    json.dump(res, open(f"{OUT}/medidas-neutra.json", "w"), ensure_ascii=False, indent=1)
else:
    import whisper
    from qwen_tts import Qwen3TTSModel
    i = int(sys.argv[2]); l = lineas[i]
    ref, rt = "zaffiro/neutra/elegida.wav", open("zaffiro/neutra/elegida.txt", encoding="utf-8").read()
    asr = whisper.load_model("small", device="cpu")
    mdl = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
    best = None
    for seed in (11, 23, 37):
        torch.manual_seed(seed)
        w, sr = mdl.generate_voice_clone(text=l, language="Spanish", ref_audio=ref, ref_text=rt, max_new_tokens=500)
        a = np.asarray(w[0], dtype="float32"); sf.write("/tmp/x.wav", a, sr)
        s = sim(l, asr.transcribe("/tmp/x.wav", language="es", fp16=False)["text"])
        print(seed, round(s, 3), flush=True)
        if best is None or s > best[0]: best = (s, a)
        if s >= 0.93: break
    sf.write(f"{OUT}/frase-{i:02d}.wav", best[1], sr)
    json.dump({"sim": round(best[0], 3), **medir(f"{OUT}/frase-{i:02d}.wav", l)}, open(f"{OUT}/frase-{i:02d}.json", "w"))
