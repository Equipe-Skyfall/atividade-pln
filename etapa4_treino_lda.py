"""ETAPA 4 — Treino do LDA (Latent Dirichlet Allocation).

Recebe o corpus em bag-of-words e o número de tópicos k, e aprende:
  - para cada tópico, o peso de cada palavra          (lda.show_topic)
  - para cada documento, a probabilidade de cada tópico (lda.get_document_topics)

O treino é não supervisionado: o LDA não vê as pastas de assunto, só as contagens de palavras.
Ele começa com tópicos aleatórios e, a cada passada pelo corpus, reatribui cada palavra ao tópico
que já é forte naquele documento e que já usa muito aquela palavra. Palavras que aparecem juntas
nos mesmos documentos acabam no mesmo tópico.

Esta etapa treina UM modelo. A etapa 5 treina vários e escolhe o melhor.

Uso:  python etapa4_treino_lda.py     (treina um modelo de exemplo e mostra os tópicos)
"""
from gensim.corpora import Dictionary
from gensim.models import LdaModel

import config


def treinar_lda(corpus, dicionario: Dictionary, k: int, semente: int) -> LdaModel:
    return LdaModel(
        corpus=corpus,
        id2word=dicionario,
        num_topics=k,               # número de tópicos
        passes=config.PASSES,       # quantas vezes o treino percorre o corpus inteiro
        iterations=config.ITERACOES,
        alpha="auto",       # aprende o quanto cada documento mistura tópicos
        eta="auto",         # aprende o quanto cada tópico mistura palavras
        random_state=semente,  # semente fixa = resultado reproduzível
    )


if __name__ == "__main__":
    from etapa1_extracao import ler_pasta, listar_assuntos
    from etapa2_preprocessamento import preprocessar_corpus
    from etapa3_bag_of_words import gerar_bag_of_words

    textos, _ = preprocessar_corpus(ler_pasta())
    dicionario, corpus = gerar_bag_of_words(textos)
    k = len(listar_assuntos())
    print(f"Treinando um LDA com k = {k} tópicos (semente 0)...\n")
    lda = treinar_lda(corpus, dicionario, k, semente=0)
    for t in range(k):
        print(f"T{t:<2d}", ", ".join(palavra for palavra, _ in lda.show_topic(t, topn=8)))
    print("\nOs tópicos ainda não têm nome: a etapa 6 (rotulagem) dá o nome de cada um.")
