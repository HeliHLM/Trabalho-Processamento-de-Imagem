import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

import config as cfg
from processamento import ler_rgb, perturbar, preprocessar

# A rede foi treinada com fotos ajustadas por esta média e este desvio.
# Precisamos ajustar nossas fotos do mesmo jeito, senão ela "estranha" os números.
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ==========================================
# 1. PREPARAÇÃO E LEITURA DAS LISTAS
# ==========================================
def preparar():
    """Fixa as seeds (resultado sempre igual) e cria as pastas de saída."""
    sys.stdout.reconfigure(encoding="utf-8")   # para os acentos aparecerem no terminal do Windows
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.set_num_threads(cfg.THREADS)        # usa só 4 núcleos, como o computador mínimo
    for pasta in (cfg.FIGURAS, cfg.TABELAS, cfg.MODELOS, cfg.PREDICOES, cfg.PESOS):
        pasta.mkdir(parents=True, exist_ok=True)


def ler_manifesto(nome):
    """Lê uma das listas do professor: 'train', 'validation' ou 'robustness'."""
    df = pd.read_csv(cfg.MANIFESTOS / f"{nome}.csv")
    # No robustness.csv a coluna do caminho da foto tem outro nome; padronizamos.
    return df.rename(columns={"source_image_path": "image_path"})


def salvar_csv(df, caminho):
    """Salva uma tabela em CSV (UTF-8, sem coluna de índice), igual em qualquer sistema."""
    df.to_csv(caminho, index=False, encoding="utf-8", lineterminator="\n")


# ==========================================
# 2. O "OLHO": MobileNetV3-Small
# ==========================================
def carregar_rede():
    """Carrega a MobileNetV3-Small já treinada no ImageNet.
    Os pesos (10 MB) ficam na pasta pesos/; só baixam se não estiverem lá.
    """
    torch.hub.set_dir(str(cfg.PESOS))
    rede = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    # A rede original termina dizendo "é um cachorro", "é um carro"...
    # Tiramos essa última parte: ficamos só com os 576 números que descrevem a foto.
    rede.classifier = torch.nn.Identity()
    return rede.eval()   # modo de uso (não de treino): a rede fica congelada


def _preparar_imagem(linha, c):
    """Caminho de UMA foto: abrir -> (estragar) -> tratar -> ajustar para a rede."""
    img = ler_rgb(os.path.join(cfg.DADOS, linha.image_path))
    if hasattr(linha, "perturbation"):              # só as linhas de robustez têm estrago
        img = perturbar(img, linha.perturbation, linha.parameters, linha.seed)
    # Trata a foto (versão c), passa de 0-255 para 0-1 e aplica a média/desvio do ImageNet.
    x = (preprocessar(img, c).astype(np.float32) / 255.0 - MEDIA) / DESVIO
    return x.transpose(2, 0, 1)   # a rede espera (cores, altura, largura)


@torch.inference_mode()   # só usamos a rede, não treinamos: mais rápido e gasta menos memória
def extrair(rede, df, c):
    """Passa todas as fotos de uma lista pela rede.
    Devolve: uma tabela com 576 números por foto e o tempo gasto em segundos.
    """
    linhas = list(df.itertuples(index=False))
    saida, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(cfg.THREADS) as ex:      # prepara 4 fotos ao mesmo tempo
        for i in range(0, len(linhas), cfg.LOTE):    # de 64 em 64 fotos
            lote = list(ex.map(lambda r: _preparar_imagem(r, c), linhas[i:i + cfg.LOTE]))
            saida.append(rede(torch.from_numpy(np.stack(lote))).numpy())
    return np.vstack(saida), time.perf_counter() - t0


# ==========================================
# 3. O "DECISOR": Regressão Logística
# ==========================================
def novo_classificador(C):
    """Cria o decisor, ainda sem saber nada. Duas peças em sequência:
      - StandardScaler: põe os 576 números na mesma escala (como converter
        moedas diferentes para reais antes de comparar);
      - LogisticRegression: aprende quais números indicam cada tecido.
        C controla o quanto ele pode "decorar" os exemplos (menor = decora menos).
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=cfg.MAX_ITER, C=C, random_state=cfg.SEED),
    )
