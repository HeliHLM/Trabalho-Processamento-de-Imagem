import io

import cv2
import numpy as np
from PIL import Image

import config as cfg

cv2.setNumThreads(1)   # quem divide o trabalho entre os 4 núcleos é o modelo.py



# 1. ABRIR A FOTO
def ler_rgb(caminho):
    """Abre uma foto TIFF e devolve a tabela de pixels em RGB."""
    # Lemos o arquivo com o numpy e decodificamos com o OpenCV porque o jeito comum
    # (cv2.imread) não funciona no Windows quando o caminho tem acento.
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    img = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Não foi possível abrir a imagem: {caminho}")
    # O OpenCV abre em BGR (azul, verde, vermelho). Trocamos para RGB.
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)



# 2. ESTRAGAR A FOTO (perturbações do robustness.csv)
def ler_parametros(texto):
    """Transforma o texto do CSV em números.
    Exemplo: 'brightness=0.15;contrast=1.20' -> {'brightness': 0.15, 'contrast': 1.2}
    """
    return {k.strip(): float(v) for k, v in
            (item.split("=", 1) for item in str(texto).split(";") if "=" in item)}


def perturbar(img, tipo, parametros, seed):
    """Aplica UM estrago, exatamente como está numa linha do robustness.csv.
    Se faltar algum parâmetro, o programa para com erro, em vez de inventar um valor.
    """
    p = ler_parametros(parametros)

    # --- Brilho e contraste: foto mais clara/escura e com mais/menos contraste ---
    if tipo == "brightness_contrast":
        # O professor não disse a fórmula; ESTA É UMA SUPOSIÇÃO NOSSA (a mais comum):
        #   - contraste: afasta (ou aproxima) cada pixel do cinza médio (127,5);
        #   - brilho: soma uma fração de 255 (0,15 = +38 tons mais claro).
        x = (img.astype(np.float32) - 127.5) * p["contrast"] + 127.5 + p["brightness"] * 255.0
        return np.clip(x, 0, 255).astype(np.uint8)   # corta o que passou de 0 a 255

    # --- JPEG: salva a foto com compressão forte e abre de novo (aparecem "quadradinhos") ---
    if tipo == "jpeg":
        buf = io.BytesIO()                       # um "arquivo" na memória, sem tocar no disco
        Image.fromarray(img).save(buf, format="JPEG", quality=int(p["quality"]))
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))

    # --- Desfoque gaussiano: foto "tremida"/borrada ---
    if tipo == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=p["sigma"], sigmaY=p["sigma"])

    # --- Ruído gaussiano: granulado, como foto tirada no escuro ---
    if tipo == "gaussian_noise":
        # A seed da linha garante que o granulado sorteado seja sempre o mesmo.
        ruido = np.random.default_rng(int(seed)).normal(0.0, p["stddev"], img.shape)
        x = img.astype(np.float32) + ruido.astype(np.float32)
        return np.clip(x, 0, 255).astype(np.uint8)

    raise ValueError(f"Perturbação desconhecida: {tipo}")



# 3. TRATAR A FOTO (a nossa proposta)
def suavizar(img, sigma):
    """FILTRO GAUSSIANO = desfoque leve proposital.
    Cada pixel vira a média dele com os vizinhos (os mais perto pesam mais).
    Apaga granulado e quadradinhos de JPEG, mas também detalhes muito finos.
    sigma = força do desfoque.
    """
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def lab_clahe(img, clip):
    """LAB + CLAHE = realce de contraste só na luz, sem mexer na cor.

    Passo 1: RGB -> LAB. O LAB separa a foto em:
             L = luz (claro/escuro) | a e b = a cor.
    Passo 2: CLAHE só no L. Ele aumenta o contraste pedacinho por pedacinho
             (grade 8x8), com um "freio" (clip) para não exagerar.
    Passo 3: junta de novo e volta para RGB.
    Assim o roxo e o rosa dos corantes H&E não são alterados diretamente.
    """
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))      # passo 1
    # Criamos um CLAHE novo a cada foto porque o mesmo objeto não pode ser
    # usado por duas fotos ao mesmo tempo (o programa processa 4 por vez).
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=cfg.CLAHE_GRADE).apply(l)   # passo 2
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)   # passo 3


def preprocessar(img, c):
    """Aplica o tratamento de uma das 4 versões.
    c diz qual versão e quais valores, por exemplo:
        {'modo': 'gauss', 'sigma': 1.0, 'clip': None}
    Na versão combinada, o desfoque vem ANTES do CLAHE, para que o CLAHE
    não realce o granulado.
    """
    if c["modo"] not in cfg.MODOS:
        raise ValueError(f"Modo desconhecido: {c['modo']}")
    if c["modo"] in ("gauss", "gauss_lab_clahe"):
        img = suavizar(img, c["sigma"])
    if c["modo"] in ("lab_clahe", "gauss_lab_clahe"):
        img = lab_clahe(img, c["clip"])
    return img   # na versão "rgb", a foto passa sem mudança
