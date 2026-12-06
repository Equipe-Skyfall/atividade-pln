"""ETAPA 5 — Escolha do número de tópicos (k) e do melhor modelo.

  1. Define quais valores de k testar                                    -> valores_de_k()
       None   = um tópico por pasta de assunto (padrão, config.NUM_TOPICOS)
       "auto" = testa config.FAIXA_TOPICOS (6, 8, ..., 16)
       número = k fixo
  2. O LDA começa de um ponto aleatório e pode cair em soluções ruins. Por isso treinamos
     um modelo por semente (24), em paralelo, um por núcleo da CPU    -> escolher_melhor_modelo()
  3. Cada modelo recebe uma nota de coerência C_v                       -> calcular_coerencia()
  4. Fica o modelo de maior coerência

Uso:  python etapa5_escolha_do_modelo.py        (k = número de pastas de assunto)
      python etapa5_escolha_do_modelo.py 8      (força k = 8)
      python etapa5_escolha_do_modelo.py auto   (testa a faixa de k e escolhe pela coerência)
(roda o treino completo, igual a python treinar.py)
"""
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel

import config
from etapa1_extracao import listar_assuntos
from etapa4_treino_lda import treinar_lda


def valores_de_k(k: int | str | None, pasta=config.PASTA_EXEMPLOS) -> list[int]:
    """Passo 1: quais números de tópicos serão testados."""
    if k == "auto":
        return list(config.FAIXA_TOPICOS)
    if k is None:
        return [len(listar_assuntos(pasta))]     # uma pasta de assunto = um tópico
    return [int(k)]


def calcular_coerencia(lda: LdaModel, textos, dicionario: Dictionary) -> float:
    """Passo 3: C_v mede se as palavras principais de cada tópico costumam aparecer juntas
    nos mesmos documentos (0 a 1, maior = tópicos mais fáceis de interpretar)."""
    return CoherenceModel(
        model=lda, texts=textos, dictionary=dicionario, coherence="c_v", processes=1
    ).get_coherence()


def _treinar_e_avaliar(corpus, dicionario, textos, k, semente):
    """Executado em um processo separado: treina um modelo (etapa 4) e calcula sua coerência."""
    lda = treinar_lda(corpus, dicionario, k, semente)
    return k, semente, calcular_coerencia(lda, textos, dicionario), lda


def escolher_melhor_modelo(corpus, dicionario, textos, lista_k, ao_progresso=None):
    """Passos 2 e 4: treina um modelo para cada (k, semente), em paralelo, e devolve o de maior coerência.

    Devolve (melhor_lda, k, coerência, {k: melhor coerência obtida com esse k}).
    """
    melhor_lda, melhor_k, melhor_coerencia = None, None, -1.0
    coerencia_por_k = {}
    combinacoes = [(k, s) for k in lista_k for s in config.SEMENTES]
    # Cada processo usa 1 thread de cálculo para os processos não disputarem os núcleos
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    contexto = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=config.PROCESSOS, mp_context=contexto) as executor:
        tarefas = [executor.submit(_treinar_e_avaliar, corpus, dicionario, textos, k, s)
                   for k, s in combinacoes]
        for i, tarefa in enumerate(as_completed(tarefas), start=1):
            k, semente, coerencia, lda = tarefa.result()
            coerencia_por_k[k] = max(coerencia, coerencia_por_k.get(k, -1.0))
            if coerencia > melhor_coerencia:
                melhor_lda, melhor_k, melhor_coerencia = lda, k, coerencia
            if ao_progresso:
                ao_progresso(i, len(combinacoes))
    for k in sorted(coerencia_por_k):
        print(f"  k = {k:2d}  melhor coerência = {coerencia_por_k[k]:.4f}")
    return melhor_lda, melhor_k, melhor_coerencia, coerencia_por_k


if __name__ == "__main__":
    from treinar import treinar

    argumento = sys.argv[1] if len(sys.argv) > 1 else config.NUM_TOPICOS
    treinar(argumento if argumento in (None, "auto") else int(argumento))
