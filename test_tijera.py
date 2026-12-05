"""python test_tijera.py  (o pytest): la tijera abre las piernas por su hueco, no por el centro del recuadro."""
import numpy as np
from app import animar, separacion_piernas


def muneco():
    """46x60: brazo largo a la izquierda y herramienta a la derecha; el centro del recuadro (23) cae DENTRO de la pierna izquierda (20..26)."""
    a = np.zeros((60, 46, 4), np.uint8)
    a[10:30, 20:36] = 255   # torso
    a[14:17, 0:20] = 255    # brazo
    a[20:24, 36:46] = 255   # herramienta
    a[30:60, 20:27] = 255   # pierna izquierda
    a[30:60, 29:36] = 255   # pierna derecha
    return a


def rendijas(alfa, maxw):
    """Tramos transparentes de 1..maxw px con opaco a los dos lados."""
    n = 0
    for fila in alfa:
        p = np.flatnonzero(np.diff(np.r_[0, fila, 0].astype(int)))   # suben en p[0::2], bajan en p[1::2]
        hueco = p[2::2] - p[1:-1:2]
        n += int(((hueco >= 1) & (hueco <= maxw)).sum())
    return n


def test_corta_entre_las_piernas():
    assert separacion_piernas(muneco(), 33) in (27, 28)


def test_sin_rendijas_dentro_de_las_piernas():
    fr = animar(muneco(), "tijera", 8, 3, .25, .55)
    base = rendijas(fr[0][..., 3] > 0, 6)
    assert all(rendijas(f[..., 3] > 0, 6) <= base for f in fr)


if __name__ == "__main__":
    test_corta_entre_las_piernas(); test_sin_rendijas_dentro_de_las_piernas(); print("bien")
