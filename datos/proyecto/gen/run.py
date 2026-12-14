# Re-voz: vuelve a narrar un guion de guiones/ con otra voz (Qwen3-TTS, Apache-2.0) y saca los tiempos por palabra.
# Uso (desde datos/proyecto/gen): python run.py <motor> <guion-sin-.txt>
# Motores:
#   qwen-calena  -> voz caleña diseñada (sintética, fija: ref/calena.wav)
#   qwen-clon    -> voz normal (ref/normal.wav)
# Salida: out/<motor>/<guion>.mp3 y .json (mismo formato que generar_voz.py: {"palabras":[{palabra,inicio,dur}]})
import difflib, gc, json, os, re, subprocess, sys, unicodedata
import numpy as np, soundfile as sf, torch, whisper

motor, guion = sys.argv[1], sys.argv[2]
OUT = f"out/{motor}"; os.makedirs(OUT, exist_ok=True)
PAUSA = {".": 0.45, "?": 0.5, "!": 0.45, ":": 0.3, ",": 0.2}

PARR = []
def lineas_guion(path):
    out = []
    for l in open(path, encoding="utf-8"):
        l = l.strip()
        if not l or l.startswith("#") or l.lower().startswith("voz:") or l.lower().startswith("fuentes:"): continue
        l = re.sub(r"\[[^\]]*\]", "", l).strip()
        if l:
            ss = [x.strip() for x in re.split(r"(?<=[.?!])\s+(?=[¿¡A-ZÁÉÍÓÚÑ0-9])", l) if x.strip()]
            PARR.extend([len(set(PARR))] * len(ss)); out += ss
    return out

def norm(w):
    w = unicodedata.normalize("NFD", w.lower())
    return "".join(c for c in w if c.isalnum())

lineas = lineas_guion(f"guiones/{guion}.txt")
SEMILLA = int(os.environ.get("SEMILLA", "11"))

LANG = "English" if motor.startswith("qwen-grit") else "Spanish"
WL = "en" if LANG == "English" else "es"
asr = whisper.load_model("small", device="cpu")
if motor.startswith("qwen"):
    from qwen_tts import Qwen3TTSModel
if False:
    pass
elif motor == "qwen-calena":
    ref = "ref/calena.wav"
    ref_txt = "¡Ey, mirá! Esto que te voy a contar me pasó de verdad, parce... y todavía me da escalofrío."
    if not os.path.exists(ref):
        d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
        desc = ("Hombre joven de Cali, Colombia, de unos 20 años, acento caleño marcado, cantadito y cálido, habla con voseo. "
                "Narrador de historias de miedo para redes: muy expresivo, susurra en el suspenso y se asusta de verdad, con pausas dramáticas.")
        torch.manual_seed(7)
        w, sr = d.generate_voice_design(text=ref_txt, language="Spanish", instruct=desc, max_new_tokens=600)
        sf.write(ref, np.asarray(w[0], dtype="float32"), sr)
        del d; gc.collect()
elif motor == "qwen-grit":
    ref = "ref/grit.wav"
    ref_txt = "Hi. I'm Grit. I'm half a millimeter long, I've been to space, and honestly? I'm still not impressed."
    if not os.path.exists(ref):
        d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
        desc = ("Young adult American male narrator, around 30, warm and slightly raspy medium-low voice. "
                "Dry, deadpan sense of humor, calm and confident, genuinely curious. Clear diction, relaxed storytelling pace "
                "like a friendly science documentary host, small smile in the voice on the jokes.")
        torch.manual_seed(int(os.environ.get("SEMILLA_VOZ", "5")))
        w, sr = d.generate_voice_design(text=ref_txt, language="English", instruct=desc, max_new_tokens=600)
        sf.write(ref, np.asarray(w[0], dtype="float32"), sr)
        del d; gc.collect()
elif motor == "qwen-grit2":
    ref = "ref/grit2.wav"
    ref_txt = "Hi! I'm Grit! I'm half a millimeter long, I've been to SPACE... and honestly? Still not impressed. Ha!"
    if not os.path.exists(ref):
        d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
        desc = ("Voice of a small, cute animated cartoon character, a cheeky little creature. Young male, bright and slightly "
                "high-pitched, bouncy and very energetic, big expressive range: excited, playful, sarcastic, mock-dramatic. "
                "Laughs a little on the jokes, fast comedic timing, like a lovable sidekick in an animated movie. Clear American English.")
        torch.manual_seed(int(os.environ.get("SEMILLA_VOZ", "5")))
        w, sr = d.generate_voice_design(text=ref_txt, language="English", instruct=desc, max_new_tokens=600)
        sf.write(ref, np.asarray(w[0], dtype="float32"), sr)
        del d; gc.collect()
elif motor == "qwen-grit3":
    ref = "ref/grit3.wav"
    ref_txt = "Hi! I'm Grit! I'm half a millimeter long, I've been to SPACE... and honestly? Still not impressed. Ha!"
    if not os.path.exists(ref):
        d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
        desc = ("Young adult man in his twenties voicing a funny animated cartoon hero. Medium pitch, a little nasal and raspy, "
                "upbeat and cheeky, very expressive: excited, sarcastic, mock-scared, laughs on the jokes. Quick comedic timing, "
                "like a sidekick in an animated movie or a popular YouTube animator. Clear American English.")
        torch.manual_seed(int(os.environ.get("SEMILLA_VOZ", "5")))
        w, sr = d.generate_voice_design(text=ref_txt, language="English", instruct=desc, max_new_tokens=600)
        sf.write(ref, np.asarray(w[0], dtype="float32"), sr)
        del d; gc.collect()
elif motor == "qwen-clon":
    ref = "ref/normal.wav"
    ref_txt = asr.transcribe(ref, language="es", fp16=False)["text"].strip()
else:
    sys.exit(f"motor desconocido: {motor}")

if motor.startswith("qwen"):
    # bfloat16 is only fast on CPUs that support it natively; elsewhere it is ~10x slower than float32
    _flags = open("/proc/cpuinfo").read()
    _dt = torch.bfloat16 if ("avx512_bf16" in _flags or "amx_bf16" in _flags) else torch.float32
    print("cpu:", next((l.split(":", 1)[1].strip() for l in _flags.splitlines() if l.startswith("model name")), "?"), "| dtype:", _dt, flush=True)
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=_dt)
audio, palabras, t0, SR, info = [], [], 0.0, None, []
for li, l in enumerate(lineas):
    nw = len(l.split())
    lim = int(min(700, 12 * (0.75 * nw + 2.5)))  # tope de tokens segun palabras, evita que se desboque
    for intento in range(3):
        torch.manual_seed(SEMILLA + intento)
        w, sr = m.generate_voice_clone(text=l, language=LANG, ref_audio=ref, ref_text=ref_txt, max_new_tokens=lim)
        x = np.asarray(w[0], dtype="float32")
        if len(x) / sr < 0.62 * nw + 2.0: break
        print(f"{guion} {li + 1}: muy largo ({len(x) / sr:.1f} s), reintento", flush=True)
    SR = sr
    # recorta silencio de las puntas
    nz = np.where(np.abs(x) > 0.01)[0]
    if len(nz): x = x[max(0, nz[0] - int(0.05 * sr)): nz[-1] + int(0.08 * sr)]
    sf.write("/tmp/linea.wav", x, sr)
    r = asr.transcribe("/tmp/linea.wav", language=WL, fp16=False, word_timestamps=True, initial_prompt=l)
    hw = [(ww["word"].strip(), ww["start"], ww["end"]) for s in r["segments"] for ww in s.get("words", [])]
    toks = l.split()
    a, b = [norm(t) for t in toks], [norm(h[0]) for h in hw]
    tiempos = [None] * len(toks)
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        for k in range(blk.size): tiempos[blk.a + k] = (hw[blk.b + k][1], hw[blk.b + k][2])
    # interpola las palabras que whisper no alineó
    dur = len(x) / sr
    for i in range(len(toks)):
        if tiempos[i] is None:
            prev = next((tiempos[j][1] for j in range(i - 1, -1, -1) if tiempos[j]), 0.0)
            nxt_i = next((j for j in range(i + 1, len(toks)) if tiempos[j]), None)
            nxt = tiempos[nxt_i][0] if nxt_i is not None else dur
            gap = (nxt - prev) / ((nxt_i if nxt_i is not None else len(toks)) - i + 1)
            tiempos[i] = (prev + gap * 0.1, prev + gap)
    for t, (s, e) in zip(toks, tiempos):
        palabras.append({"palabra": t.strip("—"), "inicio": round(t0 + s, 3), "dur": round(max(0.06, e - s), 3)})
    info.append({"texto": l, "parrafo": PARR[li], "t0": round(t0, 3), "dur": round(dur, 3)})
    pausa = PAUSA.get(l.rstrip()[-1], 0.35) + (0.25 if l.rstrip().endswith("...") else 0)
    audio += [x, np.zeros(int(sr * pausa), dtype="float32")]
    t0 += dur + pausa
    print(f"{guion} {li + 1}/{len(lineas)} ok", flush=True)

sf.write("/tmp/full.wav", np.concatenate(audio), SR)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/full.wav", "-af", "loudnorm=I=-16:TP=-1.5", "-b:a", "160k", f"{OUT}/{guion}.mp3"], check=True)
json.dump({"motor": motor, "semilla": SEMILLA, "texto": " ".join(lineas), "lineas": info, "palabras": palabras}, open(f"{OUT}/{guion}.json", "w"), ensure_ascii=False, indent=1)
print("listo", guion, motor, len(palabras), "palabras", round(t0, 2), "s")
