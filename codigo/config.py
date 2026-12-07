import os
from pathlib import Path


RAIZ = Path(__file__).resolve().parent.parent


# 1. ONDE ESTÃO AS FOTOS DO PROFESSOR
ZIP_DADOS = RAIZ / "dados" / "PathoShift-CRC-images.zip"
_PADRAO = RAIZ / "dados" / "PathoShift-CRC-images"
_LUGARES = [_PADRAO, RAIZ.parent / "arquivos mandados" / "PathoShift-CRC-images"]
if os.environ.get("PATHOSHIFT_DADOS"):
    DADOS = Path(os.environ["PATHOSHIFT_DADOS"])
else:
    DADOS = next((p for p in _LUGARES if (p / "manifests").exists()), _PADRAO)
MANIFESTOS = DADOS / "manifests"                  # as listas de fotos (train, validation...)
AVALIADOR = DADOS / "evaluate_pathoshift_crc.mjs" # o corretor oficial do professor

# "Impressão digital" (SHA-256) de cada lista oficial.
# Se alguém usar uma lista diferente, mesmo que mude uma letra só, o programa avisa.
SHA256 = {
    "train": "b8e28c049e5917b8aff98d5647cc78bd02925d9c418d41b19948385c232723d1",
    "validation": "c85509a2d4dfe718f02e44b5c08c380c58282e932691ea354be901e86f5c9bf6",
    "robustness": "29bb8b6fcb366bdd03de4814d628012b995de5d16fae8c54f9ca62992d83e357",
}


# 2. ONDE SALVAR O QUE O PROGRAMA PRODUZ
PESOS = RAIZ / "pesos"                    # a rede MobileNet já treinada (10 MB)
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"          # gráficos e painéis de imagens
TABELAS = RESULTADOS / "tabelas"          # números em CSV
MODELOS = RESULTADOS / "modelos"          # os classificadores treinados
PREDICOES = RESULTADOS / "predicoes"      # as respostas de cada versão
ESCOLHA = RESULTADOS / "configuracao_escolhida.json"   # o que foi escolhido no treino


# 3. REPRODUTIBILIDADE 
SEED = 42            
THREADS = 4          
LOTE = 64            
MAX_ITER = 1000      


# 4. VALORES QUE VAMOS TESTAR
# A escolha do melhor valor é feita em etapa2_treino.py, só com fotos de treino.

GRADE_SIGMA = [0.5, 1.0, 1.5]     # força do desfoque gaussiano (maior = mais borrado)
GRADE_CLIP = [1.0, 2.0, 4.0]      # "freio" do CLAHE 
GRADE_C = [0.01, 0.1, 1.0]        # quanto o classificador pode "decorar" 
CLAHE_GRADE = (8, 8)              # o CLAHE divide a foto em 8 x 8 pedacinhos
FRACAO_SELECAO = 0.2              # 20% do treino vira o simulado para escolher


# 5. AS 4 VERSÕES QUE COMPARAMOS
MODOS = ["rgb", "gauss", "lab_clahe", "gauss_lab_clahe"]
NOMES = {
    "rgb": "RGB cru (baseline)",
    "gauss": "Só Gaussiano",
    "lab_clahe": "Só LAB+CLAHE",
    "gauss_lab_clahe": "Gaussiano + LAB+CLAHE",
}
# Os 4 tipos de estrago aplicados nas fotos.
PERTURBACOES = ["brightness_contrast", "gaussian_blur", "gaussian_noise", "jpeg"]
