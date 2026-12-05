"""Animador pixel local: prompt -> imagen (SDXL + LoRA opcional) -> sprite (sprite_de_crudo) -> animacion por plantilla -> GIF.
USO: python app.py  y abrir http://127.0.0.1:8790   (ver README: variables ANIMADOR_MODELO, ANIMADOR_LORA, ANIMADOR_PROMPT)
Receta retro: solo movimiento vertical recto, <=2 px en idle, piernas "tijera" en pasos enteros, nada de rotar."""
import json, math, os, threading, time, traceback, uuid
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
from PIL import Image

AQUI = Path(__file__).resolve().parent
MODELO = Path(os.environ.get("ANIMADOR_MODELO", AQUI / "modelos" / "NoobAI-XL-v1.1.safetensors"))
LORA = os.environ.get("ANIMADOR_LORA")  # opcional: .safetensors de una LoRA de estilo pixel
PROMPT = os.environ.get("ANIMADOR_PROMPT", "masterpiece, best quality, newest, absurdres, highres, pixel art, 1girl, solo, full body, "
                        "dark blue background, simple background, flat color, limited palette, standing, ")
NEGATIVO = ("worst quality, low quality, lowres, bad anatomy, bad hands, extra fingers, text, watermark, signature, blurry, realistic, 3d, "
            "gradient, anti-aliasing, multiple views, grid")
OUT = AQUI / "salida"; (OUT / "raw").mkdir(parents=True, exist_ok=True)
PUERTO = 8790

# ---------- generacion (un hilo, pipeline cargado una vez) ----------
ESTADO = {"msg": "listo", "cola": 0, "ocupado": False}
COLA, LOCK, PIPE = [], threading.Lock(), {}


def base_prompt():
    return PROMPT, NEGATIVO


def cargar_pipe():
    import torch
    from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
    from compel import Compel, ReturnedEmbeddingsType
    ESTADO["msg"] = "cargando modelo (1.ª vez ~1 min)..."
    if not MODELO.is_file(): raise FileNotFoundError(f"no esta el modelo {MODELO} (ver README)")
    p = StableDiffusionXLPipeline.from_single_file(str(MODELO), torch_dtype=torch.float16, use_safetensors=True)
    p.scheduler = EulerAncestralDiscreteScheduler.from_config(p.scheduler.config)
    if LORA:
        p.load_lora_weights(str(Path(LORA).parent), weight_name=Path(LORA).name, adapter_name="e"); p.set_adapters(["e"], [0.9])
    p.vae.to(torch.float16); p.enable_model_cpu_offload()
    c = Compel(tokenizer=[p.tokenizer, p.tokenizer_2], text_encoder=[p.text_encoder, p.text_encoder_2],
               returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
               requires_pooled=[False, True], truncate_long_prompts=False, device="cuda")
    PIPE.update(p=p, c=c, vacio=c("")[0])


def generar(prompt, negativo, seed):
    import torch
    if not PIPE: cargar_pipe()
    p, c, vacio = PIPE["p"], PIPE["c"], PIPE["vacio"]
    a, pa = c(prompt); b, pb = c(negativo)
    la, lb = a.shape[1], b.shape[1]  # el prompt largo y el negativo deben medir igual
    if la < lb: a = torch.cat([a, vacio.repeat(1, (lb - la) // vacio.shape[1], 1)], dim=1)
    if lb < la: b = torch.cat([b, vacio.repeat(1, (la - lb) // vacio.shape[1], 1)], dim=1)
    return p(prompt_embeds=a, pooled_prompt_embeds=pa, negative_prompt_embeds=b, negative_pooled_prompt_embeds=pb,
             num_inference_steps=28, guidance_scale=5.5, width=800, height=800, generator=torch.Generator("cpu").manual_seed(seed)).images[0]


def trabajador():
    while True:
        with LOCK: job = COLA.pop(0) if COLA else None
        ESTADO["cola"] = len(COLA)
        if not job: time.sleep(0.5); continue
        ESTADO["ocupado"] = True
        try:
            ESTADO["msg"] = f"generando (semilla {job['seed']})..."; t = time.time()
            im = generar(job["prompt"], job["neg"], job["seed"])
            im.save(OUT / "raw" / f"{int(time.time())}_s{job['seed']}.png"); ESTADO["msg"] = f"listo ({time.time()-t:.0f} s)"
        except Exception as e:
            traceback.print_exc(); ESTADO["msg"] = "error: " + str(e)[:200]
        ESTADO["ocupado"] = False


# ---------- animacion ----------
def animar(sp, tipo, n, amp, cuello, cintura):
    """sp RGBA recortado. Devuelve lista de RGBA todos del mismo tamano (H+amp, W+2*amp)."""
    a = np.array(sp); H, W = a.shape[:2]; yc, yw = int(H * cuello), int(H * cintura); P = amp
    frames = []
    for i in range(n):
        t = 2 * math.pi * i / n; suave = lambda ph: (1 - math.cos(t - ph)) / 2   # 0..1 sin saltos
        o = np.zeros((H + P, W + 2 * P, 4), np.uint8)
        if tipo in ("idle", "respirar"):
            lag = 0.7 if tipo == "idle" else 0.0                                  # la cabeza va un poco despues del torso
            for y in range(-P, H):
                s = 0 if y >= yw else round(amp * suave(lag if y < yc else 0))
                ys = y + s
                if 0 <= ys < H and 0 <= y + P < H + P: o[y + P, P:P + W] = a[ys]
        elif tipo == "rebote":
            s = round(amp * (1 - math.cos(2 * t)) / 2); o[P - s:P - s + H, P:P + W] = a
        else:  # tijera: las piernas se abren/cierran en pasos enteros, mas cuanto mas abajo
            o[P:P + H, P:P + W] = a; lo = np.zeros_like(o); lo[:yw + P] = o[:yw + P]
            cx = separacion_piernas(a, yw)
            for y in range(yw, H):
                d = round(amp * suave(0) * (y - yw) / max(1, H - yw)); fila = a[y]
                lo[y + P, P - d:P - d + cx] = fila[:cx]; lo[y + P, P + cx + d:P + W + d] = fila[cx:]
                lo[y + P, P + cx - d:P + cx] = fila[cx - 1]; lo[y + P, P + cx:P + cx + d] = fila[cx]   # el hueco que se abre se rellena con el borde (entrepierna, tela)
            o = lo
        frames.append(o)
    return frames


def separacion_piernas(a, yw):
    """Columna por donde abrir las piernas: la mas vacia entre ellas, no el centro del recuadro (un brazo estirado lo desplaza)."""
    cols = (a[yw:, :, 3] > 0).sum(0); x = np.where(cols)[0]
    if len(x) < 4: return a.shape[1] // 2
    i0, i1 = x[0] + (x[-1] - x[0]) // 5, x[-1] - (x[-1] - x[0]) // 5   # el 60 % central del ancho de las piernas
    return int(i0 + np.argmin(cols[i0:i1 + 1])) or 1


def solo_personaje(sp):
    """Borra chispas/efectos sueltos: se queda con el trozo mayor (alfa dilatada 2 px del sprite para que objetos en la mano sigan unidos) y recorta."""
    import cv2
    al = (np.array(sp)[..., 3] > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(al, np.ones((5, 5), np.uint8)))
    if n > 2:
        a = np.array(sp); a[lab != 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))] = 0; sp = Image.fromarray(a, "RGBA")
    return sp.crop(sp.getbbox())


def cerrar_ojos(sp, caja):
    """Parpadeo dibujado: dentro de la caja (x0,y0,x1,y1 en px del sprite, solo ojos, sin cejas) lo oscuro pasa a color piel,
    salvo el pixel oscuro mas bajo de cada columna, que queda como linea de pestanas."""
    a = np.array(sp); x0, y0, x1, y1 = caja; r = a[y0:y1, x0:x1]
    lum = r[..., :3].astype(float) @ [0.3, 0.59, 0.11]; vis = r[..., 3] > 0
    if vis.sum() < 4: return sp
    claro = vis & (lum >= np.median(lum[vis]))
    piel = np.median(r[claro][:, :3], axis=0).astype(np.uint8); oscuro = vis & (lum < 0.7 * lum[claro].mean())
    if not oscuro.any(): return sp
    tinta = r[oscuro][:, :3][np.argmin(lum[oscuro])].copy(); r[oscuro, :3] = piel     # todo lo oscuro -> piel; la linea se redibuja
    cols = np.where(oscuro.any(0))[0]; grupos = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)   # un grupo por ojo
    for g in grupos:
        y = int(round(np.mean([np.where(oscuro[:, x])[0].max() for x in g])))               # fila de la linea = parte baja del ojo
        r[y, g[0]:g[-1] + 1, :3] = tinta
    return Image.fromarray(a, "RGBA")


def preparar_sprite(raw, colores, umbral):
    from sprite import sprite_de_crudo
    return solo_personaje(sprite_de_crudo(Image.open(OUT / "raw" / Path(raw).name), umbral=umbral, colores=colores))


def crear(raw, tipo, n, amp, cuello, cintura, fps, escala, colores, umbral, fondo, caja=None):
    sp = preparar_sprite(raw, colores, umbral)
    fr = [Image.fromarray(f, "RGBA") for f in animar(sp, tipo, n, amp, cuello, cintura)]
    if caja and n >= 3:   # un cuadro cerrado cerca del final del ciclo (el cabeceo se mueve igual en ambos juegos de cuadros)
        cerr = animar(cerrar_ojos(sp, caja), tipo, n, amp, cuello, cintura); fr[n - 2] = Image.fromarray(cerr[n - 2], "RGBA")
    bb = fr[0].getbbox() or (0, 0, 1, 1)
    for f in fr[1:]: b = f.getbbox(); bb = (min(bb[0], b[0]), min(bb[1], b[1]), max(bb[2], b[2]), max(bb[3], b[3]))
    fr = [f.crop(bb) for f in fr]; w, h = fr[0].size
    bg = Image.new("RGBA", (w, h), fondo); out = []
    for f in fr:
        c = bg.copy(); c.alpha_composite(f); out.append(c.convert("RGB").resize((w * escala, h * escala), Image.NEAREST))
    nombre = f"{Path(raw).stem}_{tipo}_{uuid.uuid4().hex[:4]}"
    out[0].save(OUT / f"{nombre}.gif", save_all=True, append_images=out[1:], duration=int(1000 / fps), loop=0, disposal=2)
    hoja = Image.new("RGBA", (w * n, h)); [hoja.paste(f, (i * w, 0)) for i, f in enumerate(fr)]; hoja.save(OUT / f"{nombre}_hoja.png")
    sp.save(OUT / f"{nombre}_sprite.png")
    return nombre


# ---------- servidor ----------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        d = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_GET(self):
        ruta = self.path.split("?")[0]
        if ruta == "/": d, tipo = (AQUI / "index.html").read_bytes(), "text/html; charset=utf-8"
        elif ruta == "/api/estado":
            return self._json({**ESTADO, "raws": sorted(p.name for p in (OUT / "raw").glob("*.png"))[::-1], "base": base_prompt()[0], "neg": base_prompt()[1]})
        elif ruta.startswith("/salida/"):
            f = (OUT / ruta[8:].replace("raw/", "raw/")).resolve()
            if OUT.resolve() not in f.parents or not f.is_file(): self.send_error(404); return
            d, tipo = f.read_bytes(), "image/gif" if f.suffix == ".gif" else "image/png"
        else: self.send_error(404); return
        self.send_response(200); self.send_header("Content-Type", tipo); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            if self.path == "/api/generar":
                base, neg = base_prompt()
                with LOCK:
                    for k in range(int(q.get("n", 1))): COLA.append({"prompt": q.get("prompt") or base, "neg": neg, "seed": int(q.get("seed", 7)) + k})
                ESTADO["cola"] = len(COLA); return self._json({"ok": True})
            if self.path == "/api/sprite":
                nom = f"prev_{uuid.uuid4().hex[:6]}.png"; preparar_sprite(q["raw"], int(q["colores"]), int(q["umbral"])).save(OUT / nom); return self._json({"nombre": nom})
            if self.path == "/api/animar":
                nom = crear(q["raw"], q["tipo"], int(q["n"]), int(q["amp"]), float(q["cuello"]), float(q["cintura"]), int(q["fps"]), int(q["escala"]), int(q["colores"]), int(q["umbral"]), q["fondo"], q.get("caja"))
                return self._json({"nombre": nom})
        except Exception as e:
            traceback.print_exc(); return self._json({"error": str(e)}, 500)
        self.send_error(404)


if __name__ == "__main__":
    # CUDA falla (OOM falso) si el modelo se carga desde un hilo secundario: la GPU va en el principal y HTTP en segundo plano
    print(f"http://127.0.0.1:{PUERTO}")
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", PUERTO), H).serve_forever, daemon=True).start()
    trabajador()
