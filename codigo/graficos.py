import matplotlib

matplotlib.use("Agg")   # salva os gráficos em arquivo, sem abrir janela
import matplotlib.pyplot as plt

AZUL, LARANJA = "#257de0", "#f47230"
COR_MODO = {"rgb": "#257de0", "gauss": "#f47230",
            "lab_clahe": "#00b894", "gauss_lab_clahe": "#f2a600"}


def estilo():
    """Visual limpo: sem bordas em cima e à direita, eixos em cinza."""
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "text.color": "#191919", "font.size": 9,
    })
