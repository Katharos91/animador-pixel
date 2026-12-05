"""Convierte una imagen cruda de la IA (fondo liso) en sprite: ajuste a rejilla + recorte del fondo con umbral FINO (16 por defecto).
Con el umbral por defecto de un recorte normal (36) una camiseta negra sobre fondo azul marino queda transparente; 16 la conserva.
Para ANIMACIONES pasar ref=<imagen base>: el desfase de la rejilla y la paleta de 28 colores se toman de la base (recalcularlos por imagen y eso provoca parpadeo
entre cuadros), y recortar=False para recortar luego todos con la misma caja.
USO: from sprite import sprite_de_crudo; sp = sprite_de_crudo(Image.open(ruta))   |   python sprite.py CRUDO.png SALIDA.png [umbral]"""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image

FACTOR = 5  # la IA dibuja a 800 px con "pixeles" de 5x5: se reduce a 160 px reales


def _desfase(a, factor):
    """El desfase (dy, dx) de menor varianza dentro de cada bloque."""
    mejor = None
    for dy in range(factor):
        for dx in range(factor):
            h, w = (a.shape[0] - dy) // factor * factor, (a.shape[1] - dx) // factor * factor
            v = a[dy:dy + h, dx:dx + w].reshape(h // factor, factor, w // factor, factor, 3).var(axis=(1, 3)).mean()
            if mejor is None or v < mejor[0]: mejor = (v, dy, dx)
    return mejor[1:]


def _bloques(a, dy, dx, factor):
    h, w = (a.shape[0] - dy) // factor * factor, (a.shape[1] - dx) // factor * factor
    return a[dy:dy + h, dx:dx + w].reshape(h // factor, factor, w // factor, factor, 3).mean(axis=(1, 3)).astype(np.uint8)


def sprite_de_crudo(img, umbral=16, ref=None, recortar=True, factor=FACTOR, colores=28):
    a = np.array(img.convert("RGB")).astype(np.float32); r = a if ref is None else np.array(ref.convert("RGB")).astype(np.float32)
    dy, dx = _desfase(r, factor)
    pal = Image.fromarray(_bloques(r, dy, dx, factor)).quantize(colores, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)       # paleta de la referencia
    g = Image.fromarray(_bloques(a, dy, dx, factor)).quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB"); b = np.array(g).astype(int)
    fondo = np.median(np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]]), axis=0)
    m = (np.abs(b - fondo).sum(-1) > umbral).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); lleno = np.zeros_like(m); cv2.drawContours(lleno, cont, -1, 1, -1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lleno)
    if n > 1: gr = st[1:, cv2.CC_STAT_AREA]; lleno = np.isin(lab, 1 + np.where(gr >= 0.04 * gr.max())[0]).astype(np.uint8)
    huecos = (lleno & (np.abs(b - fondo).sum(-1) <= 8)).astype(np.uint8)         # el relleno de contornos tapa los huecos cerrados (entre brazo y cuerpo): ahi el fondo vuelve a ser transparente,
    nh, labh, sth, _ = cv2.connectedComponentsWithStats(huecos)                          # solo lo casi IDENTICO al fondo (<= 8) en trozos de >= 12 px; un tono oscuro de la ropa (camiseta negra) no cumple
    for i in range(1, nh):
        if sth[i, cv2.CC_STAT_AREA] >= 12: lleno[labh == i] = 0
    sp = Image.fromarray(np.dstack([b.astype(np.uint8), lleno * 255]), "RGBA"); return sp.crop(sp.getbbox()) if recortar else sp


if __name__ == "__main__":
    sprite_de_crudo(Image.open(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else 16).save(sys.argv[2])
