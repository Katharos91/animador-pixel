# Animador pixel

De una imagen de un personaje a un **sprite animado en pixel art** (GIF + spritesheet), en tu PC y desde el navegador.

![Interfaz](docs/interfaz.jpg)

![Ejemplo: idle con parpadeo](docs/demo_idle.gif)

## Qué hace

1. **Generar** (opcional): escribe un prompt y genera imágenes con un modelo SDXL local (y una LoRA de pixel art si tienes una).
2. **Convertir en sprite**: ajusta la imagen a una rejilla de píxeles reales (800 px → 160 px), reduce la paleta, recorta el fondo
   y borra chispas o efectos sueltos alrededor del personaje.
3. **Animar** con una plantilla, sin redibujar nada:
   - `idle`: el torso respira y la cabeza lo sigue un poco después.
   - `respirar`: solo el torso.
   - `rebote`: todo el personaje sube y baja.
   - `tijera`: las piernas se abren y se cierran (paso de caminar retro).
   - **Parpadeo**: marca un recuadro sobre los ojos y un cuadro del ciclo sale con los ojos cerrados (dibujados, no borrados).
4. **Descargar** el GIF, la spritesheet (todos los cuadros en una fila, con transparencia) y el sprite suelto.

La receta es la de los juegos retro: solo movimiento vertical recto, 1–2 px de amplitud en `idle`, pasos enteros y nada de rotar.
Así el pixel art no se deforma.

## Instalar

```
pip install -r requirements.txt
python app.py
```

y abre <http://127.0.0.1:8790> (en Windows, `animador_pixel.cmd` hace las dos cosas).

Solo con esto ya puedes **animar**: copia tus imágenes PNG en `salida/raw/` y aparecen en la galería.
Funcionan mejor las de un personaje de cuerpo entero sobre un fondo liso.

### Para generar imágenes (opcional)

Hace falta una GPU NVIDIA (probado con una RTX 3050 de 6 GB) y las librerías comentadas en `requirements.txt`
(`torch` con CUDA, `diffusers`, `transformers`, `accelerate`, `compel`).

| Variable | Qué es | Por defecto |
|---|---|---|
| `ANIMADOR_MODELO` | checkpoint SDXL en `.safetensors` (probado con NoobAI-XL v1.1) | `modelos/NoobAI-XL-v1.1.safetensors` |
| `ANIMADOR_LORA` | LoRA de estilo pixel art (opcional) | ninguna |
| `ANIMADOR_PROMPT` | el comienzo del prompt que aparece en la caja | un prompt genérico de pixel art |

Los modelos no vienen en el repo: descárgalos tú y respeta su licencia.
La primera generación tarda ~1 min más en cargar el modelo; la interfaz dice cuánto tardó cada imagen.

## Ajustes de la animación

| Campo | Para qué |
|---|---|
| Cuadros / FPS | longitud y velocidad del ciclo (8 a 8 fps es un buen `idle`) |
| Amplitud px | cuánto se mueve; en `idle`, 1–2 |
| Fila cuello % / cintura % | dónde se corta la cabeza y desde dónde las piernas quedan quietas, en % de la altura del sprite |
| Colores / Umbral recorte | tamaño de la paleta y cuánto se tiene que parecer un píxel al fondo para borrarlo (bájalo si se come ropa oscura) |
| Escala / Fondo | tamaño y color de fondo del GIF (la spritesheet sale con transparencia) |

## Archivos

- `app.py`: el servidor local (solo escucha en `127.0.0.1`), la generación y las animaciones.
- `sprite.py`: imagen de la IA → sprite (rejilla, paleta y recorte). También se puede usar solo: `python sprite.py entrada.png salida.png [umbral]`.
- `index.html`: la interfaz.
- `test_tijera.py`: comprueba que la tijera abre las piernas por su hueco (`python test_tijera.py` o `pytest`).
- `salida/`: todo lo que generas (no se sube a git).

## Licencia

MIT. Ver [LICENSE](LICENSE).
