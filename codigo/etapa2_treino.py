"""Etapa 2 - Escolhe os parâmetros e treina as 4 versões, só com train.csv.

Nada aqui lê validation.csv nem robustness.csv. Passos:
  1. separa 20% do treino (1.800 imagens, mesma quantidade por classe);
  2. cria um "simulado": estraga essas imagens com forças e seeds sorteadas;
  3. para cada versão, testa os valores da grade de config.py, treinando com os
     outros 80%, e guarda o conjunto com maior F1-macro médio no simulado;
  4. a versão final é a que teve o maior F1-macro médio no simulado;
  5. treina cada versão de novo, com as 9.000 imagens e os valores escolhidos.
"""
import json
import platform
import time
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

import config as cfg
from modelo import (carregar_rede, extrair, ler_manifesto, novo_classificador,
                    preparar, salvar_csv)


def criar_simulado(df):
    """As imagens separadas, estragadas de 4 jeitos com parâmetros sorteados."""
    rng = np.random.default_rng(cfg.SEED)
    simulado = {}
    for tipo in cfg.PERTURBACOES:
        d = df.copy()
        n = len(d)
        if tipo == "brightness_contrast":
            par = [f"brightness={b:.3f};contrast={c:.3f}" for b, c in
                   zip(rng.uniform(-.20, .20, n), rng.uniform(.80, 1.25, n))]
        elif tipo == "jpeg":
            par = [f"quality={q}" for q in rng.integers(20, 61, n)]
        elif tipo == "gaussian_blur":
            par = [f"sigma={s:.3f}" for s in rng.uniform(.5, 2.0, n)]
        else:
            par = [f"stddev={s:.3f}" for s in rng.uniform(5, 20, n)]
        d["perturbation"], d["parameters"] = tipo, par
        d["seed"] = rng.integers(0, 2**31, n)
        simulado[tipo] = d
    return simulado


def candidatos(modo):
    """Combinações de sigma e clip que fazem sentido para cada versão."""
    sigmas = cfg.GRADE_SIGMA if modo in ("gauss", "gauss_lab_clahe") else [None]
    clips = cfg.GRADE_CLIP if modo in ("lab_clahe", "gauss_lab_clahe") else [None]
    return [{"modo": modo, "sigma": s, "clip": k} for s, k in product(sigmas, clips)]


def main():
    preparar()
    rede = carregar_rede()
    treino = ler_manifesto("train")
    y = treino.label.to_numpy()
    i_aj, i_sel = train_test_split(np.arange(len(treino)), test_size=cfg.FRACAO_SELECAO,
                                   stratify=y, random_state=cfg.SEED)
    simulado = criar_simulado(treino.iloc[i_sel])

    testes, escolhidos = [], {}
    for modo in cfg.MODOS:
        print(f"\n--- {cfg.NOMES[modo]} ---", flush=True)
        melhor = None
        for c in candidatos(modo):
            X, t_ext = extrair(rede, treino, c)
            S = {t: extrair(rede, d, c)[0] for t, d in simulado.items()}
            for C in cfg.GRADE_C:
                clf = novo_classificador(C).fit(X[i_aj], y[i_aj])
                linha = {**c, "C": C,
                         "f1_limpo": f1_score(y[i_sel], clf.predict(X[i_sel]), average="macro")}
                for t in cfg.PERTURBACOES:
                    linha[t] = f1_score(y[i_sel], clf.predict(S[t]), average="macro")
                linha["f1_simulado"] = float(np.mean([linha[t] for t in cfg.PERTURBACOES]))
                testes.append(linha)
                if melhor is None or linha["f1_simulado"] > melhor["linha"]["f1_simulado"]:
                    melhor = {"linha": linha, "X": X, "t_ext": t_ext}
            print(f"  sigma={c['sigma']} clip={c['clip']}: melhor F1 no simulado = "
                  f"{max(l['f1_simulado'] for l in testes[-len(cfg.GRADE_C):]):.4f}", flush=True)

        # Treino definitivo desta versão, com as 9.000 imagens.
        linha = melhor["linha"]
        t0 = time.perf_counter()
        clf = novo_classificador(linha["C"]).fit(melhor["X"], y)
        t_fit = time.perf_counter() - t0
        n_it = int(clf[-1].n_iter_.max())
        joblib.dump(clf, cfg.MODELOS / f"modelo_{modo}.joblib")
        escolhidos[modo] = {
            "modo": modo, "sigma": linha["sigma"], "clip": linha["clip"], "C": linha["C"],
            "f1_limpo": round(linha["f1_limpo"], 4), "f1_simulado": round(linha["f1_simulado"], 4),
            "treino_extracao_s": round(melhor["t_ext"], 1), "treino_ajuste_s": round(t_fit, 1),
            "iteracoes": n_it, "convergiu": n_it < cfg.MAX_ITER,
        }
        print(f"  Escolhido: sigma={linha['sigma']} clip={linha['clip']} C={linha['C']} | "
              f"treino {melhor['t_ext']:.0f}s + {t_fit:.1f}s")

    final = max(cfg.MODOS, key=lambda m: escolhidos[m]["f1_simulado"])
    salvar_csv(pd.DataFrame(testes).round(4), cfg.TABELAS / "todos_os_testes_de_parametros.csv")
    resumo = pd.DataFrame(escolhidos.values())
    salvar_csv(resumo, cfg.TABELAS / "parametros_escolhidos.csv")
    cfg.ESCOLHA.write_text(json.dumps({
        "versao_final": final,
        "criterio": "maior F1-macro médio no simulado (20% de train.csv)",
        "seed": cfg.SEED, "threads": cfg.THREADS, "gpu": False,
        "hardware": f"{platform.system()} {platform.release()}, {platform.processor()}",
        "versoes": escolhidos,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print("\n=== PARÂMETROS ESCOLHIDOS (só com imagens de treino) ===")
    print(resumo[["modo", "sigma", "clip", "C", "f1_limpo", "f1_simulado"]].to_string(index=False))
    print("Versão final:", final)


if __name__ == "__main__":
    main()
