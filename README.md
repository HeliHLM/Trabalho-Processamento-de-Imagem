# PathoShift-CRC: LAB + CLAHE e filtro gaussiano

Trabalho final de Processamento de Imagens. Experimento acadêmico, **sem finalidade de diagnóstico**.

**Pergunta:** a equalização de contraste local no espaço CIELAB (LAB + CLAHE), isolada ou combinada com
filtragem gaussiana prévia, aumenta a robustez de um classificador leve (MobileNetV3-Small + Regressão
Logística) frente a perturbações de imagem no PathoShift-CRC, em comparação ao uso de imagens RGB cruas?

## Pastas

| Pasta | Conteúdo |
| --- | --- |
| `codigo/` | Todo o código |
| `dados/` | Onde cada pessoa coloca o pacote do professor (não vai para o GitHub) |
| `pesos/` | Pesos da MobileNetV3-Small (10 MB) |
| `resultados/` | Figuras, tabelas, modelos e predições gerados pelo código |
| `predictions_*.csv` | Os dois CSVs da entrega |

## Como executar (Windows, PowerShell)

Precisa de Python 3.13 e, para o avaliador do professor, Node.js 18 ou superior. Não precisa de GPU.

1. Baixe o repositório:

```powershell
git clone https://github.com/HeliHLM/Trabalho-Processamento-de-Imagem.git
```

2. Entre na pasta:

```powershell
cd Trabalho-Processamento-de-Imagem
```

3. Copie `PathoShift-CRC-images.zip` para a pasta `dados` e descompacte:

```powershell
py -3.13 -m zipfile -e dados\PathoShift-CRC-images.zip dados\PathoShift-CRC-images
```

4. Se tiver pouco espaço em disco, apague agora a cópia do zip que está em `dados` (veja "Espaço em disco"):

```powershell
Remove-Item dados\PathoShift-CRC-images.zip
```

5. Crie o ambiente Python neste caminho curto, fora do OneDrive (caminho longo faz a instalação falhar no Windows):

```powershell
py -3.13 -m venv $HOME\venvs\pathoshift
```

6. Instale as bibliotecas (`--no-cache-dir` evita guardar cópias no disco):

```powershell
& $HOME\venvs\pathoshift\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
```

7. Rode tudo (cerca de 25 minutos em um Ryzen 5 5600):

```powershell
& $HOME\venvs\pathoshift\Scripts\python.exe codigo\executar_tudo.py
```

Para gerar só os dois CSVs da entrega, com os modelos já treinados:

```powershell
& $HOME\venvs\pathoshift\Scripts\python.exe codigo\etapa3_predicao.py --so-final
```

Se os dados estiverem em outro lugar, antes de rodar:

```powershell
$env:PATHOSHIFT_DADOS = "D:\caminho\PathoShift-CRC-images"
```

No Linux ou macOS, use `python3.13 -m venv ~/venvs/pathoshift` e `~/venvs/pathoshift/bin/python`.

### Espaço em disco

O projeto cabe em 3 GiB livres **se os passos acima forem feitos nessa ordem**:

| Momento | Espaço usado |
| --- | ---: |
| Repositório, zip e imagens (antes de apagar o zip) | cerca de 2,8 GiB |
| Repositório, imagens e bibliotecas (sem o zip) | cerca de 2,8 GiB |
| Tudo junto, sem apagar o zip | cerca de 4,0 GiB |

## Arquivos de código

| Arquivo | O que faz |
| --- | --- |
| `config.py` | Caminhos, *seed* e valores testados |
| `processamento.py` | Perturbações oficiais, Gaussiano e LAB + CLAHE |
| `modelo.py` | MobileNetV3-Small (extrator) e Regressão Logística |
| `graficos.py` | Cores das figuras |
| `etapa0_dados.py` | Confere os dados oficiais (e descompacta o zip, se preciso) |
| `etapa1_analise.py` | Análise inicial das 11.250 imagens |
| `etapa2_treino.py` | Escolhe os parâmetros e treina, só com `train.csv` |
| `etapa3_predicao.py` | Gera as predições |
| `etapa4_avaliacao.py` | Métricas, figuras, análise de erros e avaliador oficial |
| `executar_tudo.py` | Roda as etapas 0 a 4 |

## Configuração principal

- *Seed*: 42. CPU, 4 threads.
- MobileNetV3-Small com pesos do ImageNet (torchvision, `IMAGENET1K_V1`), congelada, 576 características.
- Regressão Logística com padronização, até 1000 iterações.
- Valores testados: sigma do Gaussiano 0,5 / 1,0 / 1,5; limite do CLAHE 1 / 2 / 4; C 0,01 / 0,1 / 1.
- CLAHE com grade 8x8, só no canal L.

**Versão final: `gauss`** (filtro gaussiano com sigma 1,0 e Regressão Logística com C = 0,1).

Valores escolhidos para cada versão:

| Versão | Gaussiano (sigma) | LAB + CLAHE (limite) | C | F1 na escolha | F1 validação | F1 robustez |
| --- | :---: | :---: | :---: | ---: | ---: | ---: |
| `rgb` (baseline) | não usa | não usa | 0,01 | 0,8992 | 0,9490 | 0,8990 |
| **`gauss` (final)** | 1,0 | não usa | 0,1 | 0,9201 | 0,9543 | 0,9281 |
| `lab_clahe` | não usa | 1,0 | 0,01 | 0,8849 | 0,9398 | 0,8960 |
| `gauss_lab_clahe` | 1,0 | 1,0 | 0,1 | 0,9156 | 0,9473 | 0,9285 |

"F1 na escolha" é a nota que decidiu a versão final. Os mesmos valores estão em
`resultados/configuracao_escolhida.json`.

## Como os parâmetros e a versão final são escolhidos

O código de escolha não lê `validation.csv` nem `robustness.csv`. Ele separa 20% de `train.csv`, aplica
perturbações com forças e *seeds* sorteadas e fica com o maior F1-macro médio. O baseline passa pela mesma
escolha de C. Depois, cada versão é treinada com as 9.000 imagens de `train.csv`.

## Fórmulas assumidas

O enunciado dá os parâmetros das perturbações, mas não as fórmulas. Usamos:

- brilho/contraste: `(x - 127,5) * contrast + 127,5 + brightness * 255`, cortado em 0–255;
- JPEG: Pillow; desfoque: `cv2.GaussianBlur`; ruído: `numpy.random.default_rng(seed)`, por pixel e canal.

Fonte dos dados: ver `CITATION.md` no pacote oficial (Kather et al., 2018, Zenodo 1214456).
