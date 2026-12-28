# Una muestra de voz diseñada (Qwen3-TTS VoiceDesign, float32 para que vaya rápido en CPU).
import sys, numpy as np, torch, soundfile as sf, os
from qwen_tts import Qwen3TTSModel
sys.path.insert(0, "zaffiro")
k = sys.argv[1]
src = open("zaffiro/generar.py", encoding="utf-8").read()
ns = {}; exec(src.split('gancho =')[0].split('VOCES =', 1)[1].join(['VOCES =', '']) if False else 'VOCES =' + src.split('VOCES =', 1)[1].split('gancho =')[0], ns)
desc = ns["VOCES"][k]
lineas = [l.strip() for l in open("zaffiro/guion.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
ref_txt = "Hay aromas que se quedan en la memoria mucho tiempo después de que la persona se fue."
os.makedirs("/tmp/salida", exist_ok=True)
d = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cpu", dtype=torch.float32)
torch.manual_seed(5)
w, sr = d.generate_voice_design(text=ref_txt, language="Spanish", instruct=desc, max_new_tokens=600)
sf.write(f"/tmp/salida/ref-{k}.wav", np.asarray(w[0], dtype="float32"), sr); print("ref ok", flush=True)
torch.manual_seed(5)
w, sr = d.generate_voice_design(text=" ".join(lineas[:2]) + " Ese segundo... es tuyo.", language="Spanish", instruct=desc, max_new_tokens=900)
sf.write(f"/tmp/salida/muestra-{k}.wav", np.asarray(w[0], dtype="float32"), sr); print("muestra ok", flush=True)
