"""ETAPA 7 — Visualização interativa com pyLDAvis.

Gera resultados/visualizacao_lda.html: um mapa em que cada círculo é um tópico
(tamanho = importância no corpus, distância = quão diferentes são os tópicos).
Ao clicar em um tópico aparecem suas palavras mais relevantes.

Uso:  python etapa7_visualizacao.py   (depois abra o HTML no navegador)
"""
import pyLDAvis
import pyLDAvis.gensim_models

import config
from etapa3_treinamento import carregar_modelo

ARQUIVO_HTML = config.PASTA_RESULTADOS / "visualizacao_lda.html"


def gerar_visualizacao() -> str:
    modelo = carregar_modelo()
    painel = pyLDAvis.gensim_models.prepare(
        modelo["lda"], modelo["corpus"], modelo["dicionario"], sort_topics=False,
        mds="mmds",   # projeção 2D dos tópicos (a padrão "pcoa" falha com numpy recente)
    )
    config.PASTA_RESULTADOS.mkdir(exist_ok=True)
    pyLDAvis.save_html(painel, str(ARQUIVO_HTML))
    return pyLDAvis.prepared_data_to_html(painel)


if __name__ == "__main__":
    gerar_visualizacao()
    print(f"Visualização salva em {ARQUIVO_HTML}")
    print("Obs.: o pyLDAvis numera os tópicos a partir de 1 (Tópico 1 = T0 deste projeto).")
