"""Leitura, perturbações oficiais e pré-processamento das imagens."""
import io

import cv2
import numpy as np
from PIL import Image

import config as cfg

cv2.setNumThreads(1)   # o paralelismo é controlado em modelo.py (4 threads)


def ler_rgb(caminho):
    # np.fromfile + imdecode: cv2.imread falha no Windows se o caminho tiver acento.
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Não foi possível abrir a imagem: {caminho}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- perturbações
def ler_parametros(texto):
    """'brightness=0.15;contrast=1.20' -> {'brightness': 0.15, 'contrast': 1.2}"""
    return {k.strip(): float(v) for k, v in
            (item.split("=", 1) for item in str(texto).split(";") if "=" in item)}


def perturbar(img, tipo, parametros, seed):
    """Aplica uma linha de robustness.csv. Parâmetro ausente gera erro (KeyError)."""
    p = ler_parametros(parametros)

    if tipo == "brightness_contrast":
        # O enunciado não dá a fórmula. Adotada: contraste em torno do cinza médio
        # (127,5) e brilho somado como fração de 255.
        x = (img.astype(np.float32) - 127.5) * p["contrast"] + 127.5 + p["brightness"] * 255.0
        return np.clip(x, 0, 255).astype(np.uint8)

    if tipo == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=int(p["quality"]))
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))

    if tipo == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=p["sigma"], sigmaY=p["sigma"])

    if tipo == "gaussian_noise":
        ruido = np.random.default_rng(int(seed)).normal(0.0, p["stddev"], img.shape)
        x = img.astype(np.float32) + ruido.astype(np.float32)
        return np.clip(x, 0, 255).astype(np.uint8)

    raise ValueError(f"Perturbação desconhecida: {tipo}")


# ------------------------------------------------------------ pré-processamento
def suavizar(img, sigma):
    """Filtro gaussiano: mistura cada pixel com os vizinhos e reduz o ruído."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def lab_clahe(img, clip):
    """CLAHE só no canal L (luminosidade); a e b (cor) não são alterados."""
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    # Um objeto CLAHE por chamada: ele não é seguro entre threads.
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=cfg.CLAHE_GRADE).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def preprocessar(img, c):
    """c = configuração, por exemplo {'modo': 'gauss', 'sigma': 1.0, 'clip': None}."""
    if c["modo"] not in cfg.MODOS:
        raise ValueError(f"Modo desconhecido: {c['modo']}")
    if c["modo"] in ("gauss", "gauss_lab_clahe"):
        img = suavizar(img, c["sigma"])
    if c["modo"] in ("lab_clahe", "gauss_lab_clahe"):
        img = lab_clahe(img, c["clip"])
    return img
