import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import config as cfg
from graficos import AZUL, COR_MODO, LARANJA, estilo, plt
from modelo import ler_manifesto, preparar, salvar_csv
from processamento import ler_rgb, perturbar, preprocessar



# FERRAMENTAS DE MEDIDA
def f1m(y, p):
    # F1-macro: F1 de cada tecido, depois a média simples entre os 9.
    return f1_score(y, p, average="macro")


def ece(acerto, conf, faixas=10):
    """Calibração (ECE): a confiança é honesta?
    Separa as respostas em 10 faixas de confiança (0-10%, 10-20%, ...).
    Em cada faixa, compara a confiança média com a taxa real de acerto.
    """
    k = np.minimum((conf * faixas).astype(int), faixas - 1)
    return sum((k == i).mean() * abs(acerto[k == i].mean() - conf[k == i].mean())
               for i in range(faixas) if (k == i).any())


def ic_diferenca(y, pa, pb, n=2000):
    """Diferença de F1 entre as versões A e B, e se ela pode ser SORTE.
    Sorteia as fotos 2.000 vezes (podendo repetir foto) e recalcula a diferença.
    Fica com a faixa onde caem 95% dos sorteios (intervalo de confiança de 95%).
    Se essa faixa passa pelo zero, a diferença pode ser sorte.
    """
    rng = np.random.default_rng(cfg.SEED)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(f1m(y[i], pa[i]) - f1m(y[i], pb[i]))
    return (f1m(y, pa) - f1m(y, pb), *np.percentile(d, [2.5, 97.5]))


# PAINÉIS DE IMAGENS
def painel(df, indices, titulo, arquivo, c):
    """Mostra fotos de exemplo. Em cima: a foto estragada. Embaixo: depois do tratamento."""
    if not indices:
        return
    fig, ax = plt.subplots(2, len(indices), figsize=(2.7 * len(indices), 6.4), squeeze=False)
    for j, i in enumerate(indices):
        r = df.iloc[i]
        img = perturbar(ler_rgb(cfg.DADOS / r.image_path), r.perturbation, r.parameters, r.seed)
        ax[0, j].imshow(img)
        ax[1, j].imshow(preprocessar(img, c))
        ax[0, j].set_title(f"{r.perturbation}\nreal {r.label} | RGB cru: {r.p_rgb}\n"
                           f"final: {r.p_final} (conf. {r.conf:.2f})", fontsize=8)
        ax[0, j].axis("off")
        ax[1, j].axis("off")
    fig.suptitle(f"{titulo}\n(em cima: imagem perturbada; embaixo: após {cfg.NOMES[c['modo']]})", fontsize=10)
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / arquivo, dpi=150)
    plt.close(fig)


def painel_processamentos(rob, versoes):
    """Uma linha por estrago: original, estragada e as 3 versões tratadas."""
    fig, ax = plt.subplots(4, 5, figsize=(12.5, 10.6))
    for i, t in enumerate(cfg.PERTURBACOES):
        # Regra fixa, sem escolher a dedo: a 1ª foto de tecido NORM de cada estrago.
        r = rob[(rob.perturbation == t) & (rob.label == "NORM")].iloc[0]
        orig = ler_rgb(cfg.DADOS / r.image_path)
        pert = perturbar(orig, r.perturbation, r.parameters, r.seed)
        imgs = [("Original", orig), (f"{t}\n{r.parameters}", pert)]
        imgs += [(cfg.NOMES[m], preprocessar(pert, versoes[m])) for m in cfg.MODOS[1:]]
        for a, (titulo, img) in zip(ax[i], imgs):
            a.imshow(img)
            a.set_title(titulo, fontsize=8)
            a.axis("off")
    fig.suptitle("O que cada processamento faz com a imagem perturbada")
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "4_processamentos.png", dpi=150)
    plt.close(fig)



# GRÁFICOS DE RESUMO 
def grafico_resumo(resumo):
    """Para cada versão: nota nas fotos limpas (azul) e nas estragadas (laranja).
    A linha entre os dois pontos é a QUEDA: quanto mais curta, mais robusta a versão.
    """
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ys = np.arange(len(cfg.MODOS))[::-1]
    for y, (_, r) in zip(ys, resumo.iterrows()):
        ax.plot([r.rob_f1, r.val_f1], [y, y], color="#bbbbbb", linewidth=2, zorder=1)
        ax.scatter(r.val_f1, y, s=70, color=AZUL, zorder=2,
                   label="Fotos limpas (validação)" if y == ys[0] else None)
        ax.scatter(r.rob_f1, y, s=70, color=LARANJA, zorder=2,
                   label="Fotos estragadas (robustez)" if y == ys[0] else None)
        ax.annotate(f"{r.val_f1:.3f}", (r.val_f1, y), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8)
        ax.annotate(f"{r.rob_f1:.3f}", (r.rob_f1, y), xytext=(-8, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=8)
    ax.set_yticks(ys, [cfg.NOMES[m] for m in resumo.modo])
    ax.set_xlim(0.86, 0.975)
    ax.set_xlabel("F1-macro (maior é melhor)")
    ax.set_title("Nota nas fotos limpas e estragadas", loc="left")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.grid(axis="x", color="#eeeeee")
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "4_resumo_f1.png", dpi=150)
    plt.close(fig)


def grafico_diferencas(abl):
    """Diferença de nota na ROBUSTEZ, com o intervalo de confiança de 95%.
    Se a barrinha cruza a linha do zero, a diferença pode ser sorte.
    """
    d = abl[abl.particao == "robustness"].reset_index(drop=True)
    nomes = {"gauss - rgb": "Só Gaussiano  vs  RGB",
             "lab_clahe - rgb": "Só LAB+CLAHE  vs  RGB",
             "gauss_lab_clahe - rgb": "Gauss+CLAHE  vs  RGB",
             "gauss_lab_clahe - gauss": "Gauss+CLAHE  vs  Só Gaussiano",
             "gauss_lab_clahe - lab_clahe": "Gauss+CLAHE  vs  Só LAB+CLAHE"}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ys = np.arange(len(d))[::-1]
    ax.axvline(0, color="#666666", linewidth=1)
    for y, (_, r) in zip(ys, d.iterrows()):
        ax.plot([r.ic95_min, r.ic95_max], [y, y], color=AZUL, linewidth=2)
        ax.scatter(r.dif_f1, y, s=50, color=AZUL, zorder=2)
        txt = "real" if r.conclusivo == "sim" else "pode ser sorte"
        ax.annotate(f"{r.dif_f1:+.3f}  ({txt})", (r.ic95_max, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(ys, [nomes[c] for c in d.comparacao])
    ax.set_xlim(-0.03, 0.075)
    ax.set_xlabel("Diferença de F1-macro nas fotos estragadas (A − B)")
    ax.set_title("Diferenças com intervalo de confiança de 95%", loc="left")
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "4_diferencas_ic.png", dpi=150)
    plt.close(fig)


def main():
    preparar()
    estilo()

    # 1. CARREGAR AS RESPOSTAS DAS 4 VERSÕES
    escolha = json.loads(cfg.ESCOLHA.read_text(encoding="utf-8"))
    final, versoes = escolha["versao_final"], escolha["versoes"]
    man = {p: ler_manifesto(p) for p in ("validation", "robustness")}
    classes = sorted(man["validation"].label.unique())
    cod = {c: i for i, c in enumerate(classes)}        # troca o nome do tecido por um número (mais rápido)
    y = {p: man[p].label.map(cod).to_numpy() for p in man}   # as respostas certas

    pred, conf = {}, {}
    for m in cfg.MODOS:
        for p in man:
            d = pd.read_csv(cfg.PREDICOES / f"{m}_{p}.csv")
            assert d.image_id.tolist() == man[p].image_id.tolist(), "ordem dos image_id difere"
            pred[m, p], conf[m, p] = d.predicted_label.map(cod).to_numpy(), d.confidence.to_numpy()


    # 2. NOTAS GERAIS E POR TECIDO, PARA AS 4 VERSÕES
    resumo, por_classe = [], []
    for m in cfg.MODOS:
        linha = {"modo": m}
        for p, s in (("validation", "val"), ("robustness", "rob")):
            linha[f"{s}_acc"] = accuracy_score(y[p], pred[m, p])
            linha[f"{s}_f1"] = f1m(y[p], pred[m, p])
            linha[f"{s}_ece"] = ece(pred[m, p] == y[p], conf[m, p])
            pr, rv, f, n = precision_recall_fscore_support(y[p], pred[m, p], zero_division=0)
            por_classe += [{"modo": m, "particao": p, "classe": c, "precisao": a,
                            "revocacao": b, "f1": e, "n": k}
                           for c, a, b, e, k in zip(classes, pr, rv, f, n)]
        linha["queda_f1"] = linha["val_f1"] - linha["rob_f1"]   # quanto piora com foto estragada
        resumo.append(linha)
    resumo = pd.DataFrame(resumo).round(4)
    salvar_csv(resumo, cfg.TABELAS / "resumo.csv")
    salvar_csv(pd.DataFrame(por_classe).round(4), cfg.TABELAS / "metricas_por_classe.csv")
    print("=== RESUMO ===\n" + resumo.to_string(index=False))


    # 3. NOTA EM CADA TIPO DE ESTRAGO
    tipo = man["robustness"].perturbation.to_numpy()
    linhas = []
    for t in cfg.PERTURBACOES:
        k = tipo == t
        linhas.append({"perturbacao": t, **{m: f1m(y["robustness"][k], pred[m, "robustness"][k])
                                            for m in cfg.MODOS}})
    pert = pd.DataFrame(linhas).round(4)
    salvar_csv(pert, cfg.TABELAS / "f1_por_perturbacao.csv")
    print("\n=== F1-MACRO POR PERTURBAÇÃO ===\n" + pert.to_string(index=False))


    # 4. ABLAÇÃO: QUAL PEÇA CAUSA O EFEITO? 
    pares = [("gauss", "rgb"), ("lab_clahe", "rgb"), ("gauss_lab_clahe", "rgb"),
             ("gauss_lab_clahe", "gauss"), ("gauss_lab_clahe", "lab_clahe")]
    linhas = []
    for p in man:
        for a, b in pares:
            d, lo, hi = ic_diferenca(y[p], pred[a, p], pred[b, p])
            linhas.append({"particao": p, "comparacao": f"{a} - {b}", "dif_f1": d, "ic95_min": lo,
                           "ic95_max": hi, "conclusivo": "sim" if lo * hi > 0 else "não"})
    abl = pd.DataFrame(linhas).round(4)
    salvar_csv(abl, cfg.TABELAS / "ablacao.csv")
    print("\n=== ABLAÇÃO (diferença de F1-macro, IC 95%) ===\n" + abl.to_string(index=False))


    # 5. GRÁFICOS
    grafico_resumo(resumo)
    grafico_diferencas(abl)
    painel_processamentos(man["robustness"], versoes)

    # Barras: nota de cada versão em cada tipo de estrago.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, m in enumerate(cfg.MODOS):
        b = ax.bar(np.arange(4) + (k - 1.5) * .22, pert[m], .2, color=COR_MODO[m], label=cfg.NOMES[m])
        ax.bar_label(b, fmt="%.3f", fontsize=6.5, padding=2)
    ax.set_xticks(range(4), pert.perturbacao)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-macro")
    ax.set_title("F1-macro por perturbação oficial", pad=26)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.0))
    fig.tight_layout()
    fig.savefig(cfg.FIGURAS / "4_f1_por_perturbacao.png", dpi=150)
    plt.close(fig)

    # Matrizes de confusão: linhas = tecido verdadeiro; colunas = o que o programa disse.
    # A diagonal são os acertos; fora dela, as confusões.
    for p, nome in (("validation", "validação"), ("robustness", "robustez")):
        ms = ["rgb", final] if final != "rgb" else ["rgb"]
        fig, ax = plt.subplots(1, len(ms), figsize=(6.3 * len(ms), 5.3), squeeze=False)
        for a, m in zip(ax[0], ms):
            sns.heatmap(confusion_matrix(y[p], pred[m, p]), annot=True, fmt="d",
                        cmap="Blues", vmin=0, vmax=250, cbar=False, ax=a, annot_kws={"size": 8},
                        xticklabels=classes, yticklabels=classes)
            a.set_title(cfg.NOMES[m])
            a.set_xlabel("Predito")
            a.set_ylabel("Verdadeiro")
        fig.suptitle(f"Matriz de confusão - {nome}")
        fig.tight_layout()
        fig.savefig(cfg.FIGURAS / f"4_matriz_confusao_{p}.png", dpi=150)
        plt.close(fig)

   
    # 6. ANÁLISE DE ERROS NA ROBUSTEZ
    nomes, c_final = np.array(classes), versoes[final]
    df = man["robustness"].copy()
    df["p_rgb"], df["p_final"] = nomes[pred["rgb", "robustness"]], nomes[pred[final, "robustness"]]
    df["conf"] = conf[final, "robustness"]
    ok_rgb, ok_fin = df.p_rgb == df.label, df.p_final == df.label   # acertou? (verdadeiro/falso)

    def um_por_tipo(mascara):
        """Escolhe 1 exemplo por estrago: o de maior confiança (regra fixa, sem escolher a dedo)."""
        d = df[mascara].sort_values("conf", ascending=False).drop_duplicates("perturbation")
        return list(d.sort_values("perturbation").index)

    painel(df, um_por_tipo(ok_fin), "Acertos da configuração final", "4_erros_acertos.png", c_final)
    painel(df, um_por_tipo(~ok_fin), "Falhas com alta confiança", "4_erros_falhas.png", c_final)
    if final != "rgb":
        # Corrigidas: a foto crua errava e a versão final acertou.
        painel(df, um_por_tipo(~ok_rgb & ok_fin), "Corrigidas em relação ao RGB cru",
               "4_erros_corrigidas.png", c_final)
        # Estragadas: a foto crua acertava e a versão final errou.
        painel(df, um_por_tipo(ok_rgb & ~ok_fin), "Estragadas em relação ao RGB cru",
               "4_erros_estragadas.png", c_final)
    print(f"\nRobustez, {final} x rgb: corrigiu {(~ok_rgb & ok_fin).sum()}, "
          f"estragou {(ok_rgb & ~ok_fin).sum()}")
    comuns = (df[~ok_fin].groupby(["label", "p_final"]).size()
              .sort_values(ascending=False).rename("erros").reset_index())
    salvar_csv(comuns, cfg.TABELAS / "confusoes_mais_comuns.csv")
    print("Confusões mais comuns:\n" + comuns.head(6).to_string(index=False))


    # 7. CORRETOR OFICIAL DO PROFESSOR
    # Roda o evaluate_pathoshift_crc.mjs (precisa do Node.js) nos 2 CSVs da entrega
    # e confere se a nota dele é igual à nossa.
    node = shutil.which("node")
    if not node:
        print("\nAVISO: Node.js não encontrado; avaliador oficial NÃO foi executado.")
        return
    for p in man:
        saida = cfg.TABELAS / f"avaliador_oficial_{p}.json"
        r = subprocess.run([node, str(cfg.AVALIADOR), "--manifest", str(cfg.MANIFESTOS / f"{p}.csv"),
                            "--predictions", str(cfg.RAIZ / f"predictions_{p}.csv"),
                            "--output", str(saida)], capture_output=True, text=True, encoding="utf-8")
        if r.returncode:
            raise SystemExit(f"Avaliador oficial reprovou {p}:\n{r.stderr}")
        of = json.loads(saida.read_text(encoding="utf-8"))["f1_macro"]
        assert abs(of - f1m(y[p], pred[final, p])) < 1e-9, "F1 difere do avaliador oficial"
        print(f"Avaliador oficial OK - {p}: F1-macro = {of:.4f}")


if __name__ == "__main__":
    main()
