"""ETAPA 7 — Conteúdos predominantes em cada tópico (2ª pergunta do trabalho).

Base de tudo: a matriz documento x tópico                     -> matriz_documento_topico()
Para cada tópico:
  - as palavras mais importantes (o que o tópico "fala")      -> palavras_do_topico()
  - os documentos em que ele é mais forte (conteúdos)         -> documentos_do_topico()
Para cada documento do corpus, o seu tópico predominante      -> topico_predominante_de_cada_documento()

Gera em resultados/:
  topicos.csv            -> tópico, rótulo, palavras principais
  documento_topico.csv   -> matriz documento x tópico (probabilidades)

Uso:  python etapa7_topicos_e_conteudos.py
"""
import pandas as pd

import config
from etapa6_rotulagem import nome_topico
from modelo_salvo import carregar_modelo, carregar_rotulos


def matriz_documento_topico(modelo: dict) -> pd.DataFrame:
    """Linha = documento, coluna = tópico, valor = probabilidade do tópico no documento."""
    lda = modelo["lda"]
    linhas = []
    for bow in modelo["corpus"]:
        distribuicao = dict(lda.get_document_topics(bow, minimum_probability=0))
        linhas.append([distribuicao.get(t, 0.0) for t in range(lda.num_topics)])
    return pd.DataFrame(linhas, index=modelo["documentos"], columns=range(lda.num_topics))


def palavras_do_topico(lda, t: int, n: int = config.PALAVRAS_POR_TOPICO) -> list[tuple[str, float]]:
    """As n palavras de maior peso no tópico t: [(palavra, peso), ...]."""
    return lda.show_topic(t, topn=n)


def documentos_do_topico(matriz: pd.DataFrame, t: int, n: int = config.DOCS_POR_TOPICO) -> pd.Series:
    """Os n documentos em que o tópico t tem maior probabilidade."""
    return matriz[t].sort_values(ascending=False).head(n)


def topico_predominante_de_cada_documento(matriz: pd.DataFrame) -> pd.DataFrame:
    """Para cada documento do corpus, o tópico de maior probabilidade."""
    return pd.DataFrame({"topico": matriz.idxmax(axis=1), "probabilidade": matriz.max(axis=1)})


def exportar_csv(modelo: dict, rotulos: dict, matriz: pd.DataFrame) -> None:
    config.PASTA_RESULTADOS.mkdir(exist_ok=True)
    lda = modelo["lda"]
    pd.DataFrame([
        {
            "topico": t,
            "materia": rotulos[t]["materia"],
            "assunto": rotulos[t]["assunto"],
            "palavras": ", ".join(p for p, _ in palavras_do_topico(lda, t)),
            "documentos_principais": ", ".join(documentos_do_topico(matriz, t).index),
        }
        for t in range(lda.num_topics)
    ]).to_csv(config.PASTA_RESULTADOS / "topicos.csv", index=False)

    saida = matriz.round(4).rename(columns=lambda t: nome_topico(t, rotulos))
    saida.join(topico_predominante_de_cada_documento(matriz)).to_csv(config.PASTA_RESULTADOS / "documento_topico.csv")


if __name__ == "__main__":
    modelo = carregar_modelo()
    rotulos = carregar_rotulos()
    matriz = matriz_documento_topico(modelo)
    lda = modelo["lda"]

    for t in range(lda.num_topics):
        print("=" * 70)
        print(nome_topico(t, rotulos))
        print("  Palavras:", ", ".join(f"{p} ({peso:.3f})" for p, peso in palavras_do_topico(lda, t)))
        print("  Conteúdos predominantes:")
        for documento, prob in documentos_do_topico(matriz, t).items():
            print(f"    {prob:6.1%}  {documento}")

    exportar_csv(modelo, rotulos, matriz)
    print(f"\nCSVs salvos em {config.PASTA_RESULTADOS}/")
