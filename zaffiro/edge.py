# Muestras con voces neuronales de Microsoft (edge-tts): locutores hombres latinos.
import asyncio, os, edge_tts
OUT = "/tmp/salida"; os.makedirs(OUT, exist_ok=True)
TXT = "La gente olvida lo que le dijiste... pero nunca olvida cómo olías. Esta noche de Año Nuevo, en ese abrazo que dura un segundo de más... ese segundo, es tuyo."
async def main():
    vs = await edge_tts.list_voices()
    hombres = [v["ShortName"] for v in vs if v["Locale"].startswith("es-") and v["Gender"] == "Male"]
    open(f"{OUT}/voces.txt", "w").write("\n".join(hombres))
    for v in ["es-CO-GonzaloNeural", "es-MX-JorgeNeural", "es-US-AlonsoNeural", "es-MX-CecilioNeural"]:
        if v not in hombres: continue
        await edge_tts.Communicate(TXT, v, rate="-4%", pitch="-2Hz").save(f"{OUT}/edge-{v}.mp3")
        print(v, "ok", flush=True)
asyncio.run(main())
