# Prueba de voces con más emoción. Uso: python prueba/emocion.py <motor>
#   qwen-design   -> Qwen3-TTS VoiceDesign con instrucción de emoción por frase (Apache-2.0)
#   chatterbox    -> Chatterbox Multilingual (MIT), clon de ref/calena.wav con exageración alta
import os, sys, subprocess
import numpy as np, soundfile as sf, torch
motor = sys.argv[1]
os.makedirs("out/prueba", exist_ok=True)
LINEAS = [
    ("Esa noche escuché un silbido en el patio...", "susurrando, tenso, con miedo contenido"),
    ("¿Quién anda ahí?", "asustado de verdad, voz temblorosa, un poco más fuerte"),
    ("Nadie contestó... pero el silbido sonó otra vez, ahora detrás de mí.", "susurro aterrado, lento, casi sin aire al final"),
]
BASE = ("Hombre joven de Cali, Colombia, de unos 20 años, acento caleño marcado, cantadito y cálido, habla con voseo. "
        "Narrador de historias de miedo para redes. En esta frase: ")
audio, SR = [], None
if motor == "qwen-design":
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.bfloat16)
    for t, emo in LINEAS:
        torch.manual_seed(7)
        w, SR = m.generate_voice_design(text=t, language="Spanish", instruct=BASE + emo + ".", max_new_tokens=700)
        audio += [np.asarray(w[0], dtype="float32"), np.zeros(int(SR * 0.45), dtype="float32")]
        print("ok", t, flush=True)
elif motor == "chatterbox":
    _load = torch.load
    torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    m = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    SR = m.sr
    for (t, _), ex in zip(LINEAS, (0.75, 0.9, 0.8)):
        torch.manual_seed(7)
        w = m.generate(t, language_id="es", audio_prompt_path="ref/calena.wav", exaggeration=ex, cfg_weight=0.3)
        audio += [w.squeeze(0).numpy().astype("float32"), np.zeros(int(SR * 0.45), dtype="float32")]
        print("ok", t, flush=True)
sf.write("/tmp/p.wav", np.concatenate(audio), SR)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "/tmp/p.wav", "-af", "loudnorm=I=-16:TP=-1.5", "-b:a", "160k", f"out/prueba/{motor}.mp3"], check=True)
print("listo", motor)
