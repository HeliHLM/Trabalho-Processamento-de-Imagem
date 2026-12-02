"""Configuração única do experimento. Para mudar algo, mude só aqui."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent      # pasta do repositório

# ---------- Onde estão os dados ----------
# Padrão para quem deu git clone: dados/PathoShift-CRC-images
# Alternativas: variável de ambiente PATHOSHIFT_DADOS ou a pasta "arquivos mandados".
ZIP_DADOS = RAIZ / "dados" / "PathoShift-CRC-images.zip"
_PADRAO = RAIZ / "dados" / "PathoShift-CRC-images"
_LUGARES = [_PADRAO, RAIZ.parent / "arquivos mandados" / "PathoShift-CRC-images"]
if os.environ.get("PATHOSHIFT_DADOS"):
    DADOS = Path(os.environ["PATHOSHIFT_DADOS"])
else:
    DADOS = next((p for p in _LUGARES if (p / "manifests").exists()), _PADRAO)
MANIFESTOS = DADOS / "manifests"
AVALIADOR = DADOS / "evaluate_pathoshift_crc.mjs"

# Impressão digital dos manifestos oficiais: garante que todos usam os mesmos dados.
SHA256 = {
    "train": "b8e28c049e5917b8aff98d5647cc78bd02925d9c418d41b19948385c232723d1",
    "validation": "c85509a2d4dfe718f02e44b5c08c380c58282e932691ea354be901e86f5c9bf6",
    "robustness": "29bb8b6fcb366bdd03de4814d628012b995de5d16fae8c54f9ca62992d83e357",
}

# ---------- Onde salvar ----------
PESOS = RAIZ / "pesos"
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"
TABELAS = RESULTADOS / "tabelas"
MODELOS = RESULTADOS / "modelos"
PREDICOES = RESULTADOS / "predicoes"
ESCOLHA = RESULTADOS / "configuracao_escolhida.json"

# ---------- Reprodutibilidade ----------
SEED = 42
THREADS = 4          # o enunciado garante apenas 4 núcleos
LOTE = 64
MAX_ITER = 1000

# ---------- Valores testados (a escolha é feita em etapa2_treino.py) ----------
GRADE_SIGMA = [0.5, 1.0, 1.5]     # força do filtro gaussiano
GRADE_CLIP = [1.0, 2.0, 4.0]      # limite de contraste do CLAHE
GRADE_C = [0.01, 0.1, 1.0]        # regularização da Regressão Logística
CLAHE_GRADE = (8, 8)
FRACAO_SELECAO = 0.2              # parte do treino usada só para escolher

# ---------- Versões comparadas: com/sem Gaussiano x com/sem LAB+CLAHE ----------
MODOS = ["rgb", "gauss", "lab_clahe", "gauss_lab_clahe"]
NOMES = {
    "rgb": "RGB cru (baseline)",
    "gauss": "Só Gaussiano",
    "lab_clahe": "Só LAB+CLAHE",
    "gauss_lab_clahe": "Gaussiano + LAB+CLAHE",
}
PERTURBACOES = ["brightness_contrast", "gaussian_blur", "gaussian_noise", "jpeg"]
