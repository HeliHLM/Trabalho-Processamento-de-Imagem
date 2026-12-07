import argparse
import json
import shutil

import joblib
import numpy as np
import pandas as pd

import config as cfg
from modelo import carregar_rede, extrair, ler_manifesto, preparar, salvar_csv


def main(so_final=False):
    preparar()
    # Lê o que a etapa 2 escolheu 
    escolha = json.loads(cfg.ESCOLHA.read_text(encoding="utf-8"))
    final = escolha["versao_final"]
    rede = carregar_rede()
    tempos = []

    for modo in ([final] if so_final else cfg.MODOS):
        c = escolha["versoes"][modo]
        clf = joblib.load(cfg.MODELOS / f"modelo_{modo}.joblib")   # o decisor já treinado
        for particao in ("validation", "robustness"):

            # 1. O "OLHO" RESUME CADA FOTO 
            df = ler_manifesto(particao)
            X, seg = extrair(rede, df, c)

            # 2. O "DECISOR" DÁ A PROBABILIDADE DE CADA TECIDO
            prob = clf.predict_proba(X)   # 9 probabilidades por foto, somando 1
            # Resposta = o tecido mais provável; confiança = a probabilidade dele.
            csv = cfg.PREDICOES / f"{modo}_{particao}.csv"
            salvar_csv(pd.DataFrame({
                "image_id": df.image_id,
                "predicted_label": clf.classes_[prob.argmax(1)],
                "confidence": np.round(prob.max(1), 6),
            }), csv)

            # 3. A VERSÃO FINAL VIRA O ARQUIVO DE ENTREGA
            if modo == final:
                shutil.copy(csv, cfg.RAIZ / f"predictions_{particao}.csv")
            tempos.append({"modo": modo, "particao": particao, "segundos": round(seg, 1)})
            print(f"{modo:16s} {particao:11s} {seg:6.1f}s  (limite: 600s)", flush=True)

    if not so_final:
        salvar_csv(pd.DataFrame(tempos), cfg.TABELAS / "tempos_predicao.csv")
    print(f"\nCSVs da entrega gerados com a versão: {final}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-final", action="store_true")
    main(ap.parse_args().so_final)
