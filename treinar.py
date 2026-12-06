"""Treino completo: executa as etapas 1 a 6 em ordem e salva o resultado em modelo/.

É o que roda quando se clica em "Adicionar e retreinar" na página.

Uso:  python treinar.py         (k = número de pastas de assunto)
      python treinar.py 8       (força k = 8)
      python treinar.py auto    (testa a faixa de k e escolhe pela coerência)
"""
import sys
import time

import config
from etapa1_extracao import ler_pasta
from etapa2_preprocessamento import preprocessar_corpus
from etapa3_bag_of_words import gerar_bag_of_words
from etapa5_escolha_do_modelo import escolher_melhor_modelo, valores_de_k
from etapa6_rotulagem import nome_topico, rotular_topicos
from modelo_salvo import carregar_modelo, salvar_modelo, salvar_rotulos


def treinar(k: int | str | None = config.NUM_TOPICOS, pasta=config.PASTA_EXEMPLOS, ao_progresso=None) -> dict:
    inicio = time.time()

    documentos = ler_pasta(pasta)                               # etapa 1: arquivos -> texto
    textos, bigramas = preprocessar_corpus(documentos)          # etapa 2: texto -> palavras limpas
    dicionario, corpus = gerar_bag_of_words(textos)             # etapa 3: palavras -> bag-of-words
    print(f"{len(documentos)} documentos | vocabulário de {len(dicionario)} palavras")

    lista_k = valores_de_k(k, pasta)                            # etapa 5: quais k testar
    print(f"Treinando {len(lista_k) * len(config.SEMENTES)} modelos LDA em paralelo (k = {lista_k})...")
    lda, k, coerencia, coerencia_por_k = escolher_melhor_modelo(  # etapas 4 e 5: treina e escolhe
        corpus, dicionario, textos, lista_k, ao_progresso)
    print(f"Modelo escolhido: k = {k}, coerência = {coerencia:.4f}")

    salvar_modelo(lda, dicionario, bigramas, documentos, textos, k, coerencia, coerencia_por_k)
    modelo = carregar_modelo()
    rotulos = rotular_topicos(modelo)                           # etapa 6: dá nome aos tópicos
    salvar_rotulos(rotulos)

    for t in rotulos:
        print("  " + nome_topico(t, rotulos))
    print(f"Salvo em {config.PASTA_MODELO}/ ({time.time() - inicio:.0f} s)")
    return modelo


if __name__ == "__main__":
    argumento = sys.argv[1] if len(sys.argv) > 1 else config.NUM_TOPICOS
    treinar(argumento if argumento in (None, "auto") else int(argumento))
