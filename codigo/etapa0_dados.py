import hashlib
import zipfile

import config as cfg
from modelo import ler_manifesto, preparar


def main():
    preparar()

    # 1. DESCOMPACTAR 
    if not cfg.MANIFESTOS.exists():
        if not cfg.ZIP_DADOS.exists():
            raise SystemExit(f"Dados não encontrados.\nCopie PathoShift-CRC-images.zip para: "
                             f"{cfg.ZIP_DADOS.parent}")
        print("Descompactando os dados (só na primeira vez)...", flush=True)
        with zipfile.ZipFile(cfg.ZIP_DADOS) as z:
            z.extractall(cfg.DADOS)

    # 2. AS LISTAS SÃO AS OFICIAIS?
    # Calcula a impressão digital de cada lista e compara com a anotada em config.py.
    for nome, esperado in cfg.SHA256.items():
        achado = hashlib.sha256((cfg.MANIFESTOS / f"{nome}.csv").read_bytes()).hexdigest()
        if achado != esperado:
            raise SystemExit(f"{nome}.csv é diferente do arquivo oficial. Baixe o pacote de novo.")

    # 3 a 5. QUANTIDADES, "COLA" E FOTOS FALTANDO
    treino, val, rob = (ler_manifesto(n) for n in ("train", "validation", "robustness"))
    assert (len(treino), len(val), len(rob)) == (9000, 2250, 2250)
    assert not set(treino.image_path) & set(val.image_path), "imagem repetida entre treino e validação"
    assert set(rob.image_path) == set(val.image_path), "robustez deve usar as imagens de validação"
    faltam = [p for p in [*treino.image_path, *val.image_path] if not (cfg.DADOS / p).exists()]
    if faltam:
        raise SystemExit(f"Faltam {len(faltam)} imagens. Exemplo: {faltam[0]}")
    print(f"Dados conferidos: {len(treino)} treino, {len(val)} validação, {len(rob)} robustez.")


if __name__ == "__main__":
    main()
