"""Etapa 1 - Análise inicial dos dados (todas as imagens de treino e validação)."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import pandas as pd

import config as cfg
from graficos import AZUL, LARANJA, estilo, plt
from modelo import ler_manifesto, preparar, salvar_csv
from processamento import ler_rgb


def medir(caminho):
    img = ler_rgb(cfg.DADOS / caminho)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    cinza = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {
        "dimensao": "x".join(map(str, img.shape)),
        "hash": hashlib.md5(img.tobytes()).hexdigest(),
        "R": img[..., 0].mean(), "G": img[..., 1].mean(), "B": img[..., 2].mean(),
        "L_media": lab[..., 0].mean(), "L_contraste": lab[..., 0].std(),
        "foco": cv2.Laplacian(cinza, cv2.CV_64F).var(),   # maior = mais nítida
    }


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / nome, dpi=150)
    plt.close(fig)


def main():
    preparar()
    estilo()
    df = pd.concat([ler_manifesto("train"), ler_manifesto("validation")], ignore_index=True)
    with ThreadPoolExecutor(cfg.THREADS) as ex:
        df = pd.concat([df, pd.DataFrame(list(ex.map(medir, df.image_path)))], axis=1)
    classes = sorted(df.label.unique())

    print("Imagens por classe e partição:")
    print(df.groupby(["label", "split"]).size().unstack().to_string())
    print("\nDimensões encontradas:", df.dimensao.value_counts().to_dict())
    print("Imagens idênticas entre treino e validação:",
          len(set(df[df.split == "train"].hash) & set(df[df.split == "validation"].hash)))
    print(f"Luminosidade (canal L): média {df.L_media.mean():.1f}, "
          f"desvio entre imagens {df.L_media.std():.1f}")
    resumo = df.groupby("label")[["R", "G", "B", "L_media", "L_contraste", "foco"]].mean().round(1)
    print("\nMédias por classe:")
    print(resumo.to_string())
    salvar_csv(resumo.reset_index(), cfg.TABELAS / "analise_por_classe.csv")

    fig, eixos = plt.subplots(3, 3, figsize=(8, 8.4))
    for ax, c in zip(eixos.flat, classes):
        ax.imshow(ler_rgb(cfg.DADOS / df[df.label == c].iloc[0].image_path))
        ax.set_title(c)
        ax.axis("off")
    fig.suptitle("Um exemplo de cada classe")
    salvar(fig, "1_exemplos.png")

    cont = df.groupby(["label", "split"]).size().unstack()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for k, (s, cor, nome) in enumerate([("train", AZUL, "Treino"), ("validation", LARANJA, "Validação")]):
        b = ax.bar([i + (k - .5) * .4 for i in range(9)], cont[s], .36, color=cor, label=nome)
        ax.bar_label(b, fontsize=7)
    ax.set_xticks(range(9), classes)
    ax.set_ylabel("Imagens")
    ax.set_title("Distribuição das classes", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False)
    salvar(fig, "1_classes.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(df.L_media, bins=40, color=AZUL, edgecolor="white", linewidth=.5)
    ax.set_xlabel("Luminosidade média do canal L (0 = escuro, 255 = claro)")
    ax.set_ylabel("Imagens")
    ax.set_title("Luminosidade das 11.250 imagens")
    salvar(fig, "1_luminosidade.png")

    fig, eixos = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (col, t) in zip(eixos, [("L_media", "Luminosidade média (canal L)"),
                                    ("L_contraste", "Contraste (desvio do canal L)"),
                                    ("foco", "Nitidez (variância do Laplaciano)")]):
        ax.boxplot([df[df.label == c][col] for c in classes], showfliers=False,
                   medianprops={"color": AZUL, "linewidth": 2})
        ax.set_xticks(range(1, 10), classes, fontsize=7)
        ax.set_title(t)
    salvar(fig, "1_luz_contraste_foco.png")


if __name__ == "__main__":
    main()
