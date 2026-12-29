"""Renderização determinística de uma entrada. Nenhum gabarito é lido."""

import io

import cv2
import numpy as np

from ..paper import degrade, make, resize


def folha(b, tarefa):
    if tarefa == "COR":
        a = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
        assert a.shape == (3900, 2800)
        return a
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return make(z["signal"], "B")


def calibrada(img, cor):
    # Mesma distância física em toda a página. Cada recorte é fixo.
    assert img.shape == ((3900, 2800) if cor else (3264, 2240))
    return cv2.resize(
        img, (980, 1365) if cor else (1960, 2856), interpolation=cv2.INTER_AREA
    )


def painéis(a, cor):
    if cor:
        assert a.shape == (1365, 980)
        return [cv2.copyMakeBorder(a, 31, 32, 0, 0, cv2.BORDER_CONSTANT, value=255)]
    assert a.shape == (2856, 1960)
    return [a[y : y + 1428, x : x + 980].copy() for x in (0, 980) for y in (0, 1428)]


def montar(imagens, cor):
    assert len(imagens) == (1 if cor else 4)
    if cor:
        return imagens[0][31:1396]
    return np.hstack([np.vstack(imagens[:2]), np.vstack(imagens[2:])])


def gerar(a, cor, ident, vista, modo):
    assert vista in ("HQ", "R", "N", "RN")
    if modo == "escala35":
        # Aplica as perturbações uma só vez, na mesma escala física, antes do corte.
        b = degrade(calibrada(a, cor), vista, ident)
        return painéis(b, cor)
    if modo in ("512", "1024", "1536", "2048", "0"):
        return [resize(degrade(a, vista, ident), int(modo))]
    raise ValueError("Modo desconhecido")
