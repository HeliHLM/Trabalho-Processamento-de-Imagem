"""MobileNetV3-Small congelada (extrator) + Regressão Logística (classificador)."""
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

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)    # padrão do ImageNet
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preparar():
    """Fixa as seeds e cria as pastas de saída."""
    sys.stdout.reconfigure(encoding="utf-8")   # acentos no terminal do Windows
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    torch.set_num_threads(cfg.THREADS)
    for pasta in (cfg.FIGURAS, cfg.TABELAS, cfg.MODELOS, cfg.PREDICOES, cfg.PESOS):
        pasta.mkdir(parents=True, exist_ok=True)


def ler_manifesto(nome):
    df = pd.read_csv(cfg.MANIFESTOS / f"{nome}.csv")
    # robustness.csv usa outro nome de coluna para o caminho da imagem.
    return df.rename(columns={"source_image_path": "image_path"})


def salvar_csv(df, caminho):
    df.to_csv(caminho, index=False, encoding="utf-8", lineterminator="\n")


def carregar_rede():
    """Pesos do ImageNet, guardados em pesos/ (baixados só se não existirem)."""
    torch.hub.set_dir(str(cfg.PESOS))
    rede = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    rede.classifier = torch.nn.Identity()   # saída: vetor de 576 números
    return rede.eval()


def _preparar_imagem(linha, c):
    img = ler_rgb(os.path.join(cfg.DADOS, linha.image_path))
    if hasattr(linha, "perturbation"):
        img = perturbar(img, linha.perturbation, linha.parameters, linha.seed)
    x = (preprocessar(img, c).astype(np.float32) / 255.0 - MEDIA) / DESVIO
    return x.transpose(2, 0, 1)


@torch.inference_mode()
def extrair(rede, df, c):
    """Devolve (matriz N x 576, segundos gastos) para a configuração c."""
    linhas = list(df.itertuples(index=False))
    saida, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(cfg.THREADS) as ex:
        for i in range(0, len(linhas), cfg.LOTE):
            lote = list(ex.map(lambda r: _preparar_imagem(r, c), linhas[i:i + cfg.LOTE]))
            saida.append(rede(torch.from_numpy(np.stack(lote))).numpy())
    return np.vstack(saida), time.perf_counter() - t0


def novo_classificador(C):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=cfg.MAX_ITER, C=C, random_state=cfg.SEED),
    )
