"""Roda o experimento inteiro, na ordem:  python codigo/executar_tudo.py"""
import sys
import time

import etapa0_dados
import etapa1_analise
import etapa2_treino
import etapa3_predicao
import etapa4_avaliacao

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    for nome, etapa in (("0 DADOS", etapa0_dados), ("1 ANÁLISE", etapa1_analise),
                        ("2 TREINO", etapa2_treino), ("3 PREDIÇÃO", etapa3_predicao),
                        ("4 AVALIAÇÃO", etapa4_avaliacao)):
        print(f"\n########## ETAPA {nome} ##########", flush=True)
        etapa.main()
    print(f"\nTempo total: {(time.perf_counter() - t0) / 60:.1f} min")
