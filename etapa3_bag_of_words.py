"""ETAPA 3 — Bag-of-words (o que o LDA recebe como entrada).

  1. Dicionário: cada palavra do corpus recebe um número (id)            -> criar_dicionario()
  2. Filtro: remove palavras raras e palavras comuns demais               -> filtrar_vocabulario()
  3. Bag-of-words: cada documento vira uma lista de (id_palavra, contagem) -> texto_para_bag_of_words()

A ordem das palavras é descartada: só importa quantas vezes cada uma aparece.
Ex.: "alelo gene alelo" -> [(id de alelo, 2), (id de gene, 1)]

Uso:  python etapa3_bag_of_words.py
"""
from gensim.corpora import Dictionary

import config


def criar_dicionario(textos: list[list[str]]) -> Dictionary:
    """Passo 1: atribui um id a cada palavra que aparece no corpus."""
    return Dictionary(textos)


def filtrar_vocabulario(dicionario: Dictionary) -> None:
    """Passo 2: remove palavras em menos de MIN_DOCS documentos (pouca informação)
    e em mais de MAX_PROPORCAO dos documentos (não distinguem tópicos)."""
    dicionario.filter_extremes(no_below=config.MIN_DOCS, no_above=config.MAX_PROPORCAO)


def texto_para_bag_of_words(palavras: list[str], dicionario: Dictionary) -> list[tuple[int, int]]:
    """Passo 3: lista de palavras -> [(id_palavra, contagem), ...]. Palavras fora do vocabulário são ignoradas."""
    return dicionario.doc2bow(palavras)


def gerar_bag_of_words(textos: list[list[str]]) -> tuple[Dictionary, list[list[tuple[int, int]]]]:
    """Passos 1 a 3 para o corpus inteiro. Devolve (dicionário, corpus em bag-of-words)."""
    dicionario = criar_dicionario(textos)
    filtrar_vocabulario(dicionario)
    corpus = [texto_para_bag_of_words(texto, dicionario) for texto in textos]
    return dicionario, corpus


if __name__ == "__main__":
    from etapa1_extracao import ler_pasta
    from etapa2_preprocessamento import preprocessar_corpus

    documentos = ler_pasta()
    textos, _ = preprocessar_corpus(documentos)
    print(f"Vocabulário antes do filtro : {len(criar_dicionario(textos))} palavras")
    dicionario, corpus = gerar_bag_of_words(textos)
    print(f"Vocabulário depois do filtro: {len(dicionario)} palavras "
          f"(em ≥ {config.MIN_DOCS} documentos e ≤ {config.MAX_PROPORCAO:.0%} deles)\n")

    nome, bow = next(iter(zip(documentos, corpus)))
    print(f"Exemplo: {nome}")
    print("  bag-of-words :", bow[:8], "...")
    mais_frequentes = sorted(bow, key=lambda item: item[1], reverse=True)[:10]
    print("  em palavras  :", ", ".join(f"{dicionario[i]}×{n}" for i, n in mais_frequentes))
