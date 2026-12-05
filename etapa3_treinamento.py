"""ETAPA 3 — Treinamento do modelo LDA.

  1. Dicionário: cada palavra do corpus recebe um número (id)
  2. Bag-of-words: cada documento vira uma lista de (id_palavra, quantidade)
  3. Treino de vários modelos (cada k da faixa x cada semente aleatória)
  4. Escolha do modelo de maior coerência C_v e gravação em disco (pasta modelo/)

Uso:  python etapa3_treinamento.py        (k de config.py)
      python etapa3_treinamento.py 8      (força k = 8)
      python etapa3_treinamento.py auto   (testa a faixa de k e escolhe pela coerência)
"""
import json
import sys

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel

import config
from etapa1_extracao import carregar_pasta
from etapa2_preprocessamento import preprocessar_corpus


def criar_dicionario(textos: list[list[str]]) -> Dictionary:
    dicionario = Dictionary(textos)
    # Remove palavras raras (pouca informação) e muito comuns (não distinguem tópicos)
    dicionario.filter_extremes(no_below=config.MIN_DOCS, no_above=config.MAX_PROPORCAO)
    return dicionario


def treinar_lda(corpus, dicionario: Dictionary, k: int, semente: int) -> LdaModel:
    return LdaModel(
        corpus=corpus,
        id2word=dicionario,
        num_topics=k,
        passes=config.PASSES,
        iterations=config.ITERACOES,
        alpha="auto",       # aprende o quanto cada documento mistura tópicos
        eta="auto",         # aprende o quanto cada tópico mistura palavras
        random_state=semente,  # semente fixa = resultado reproduzível
    )


def coerencia(modelo: LdaModel, textos, dicionario: Dictionary) -> float:
    """C_v: mede se as palavras de cada tópico costumam aparecer juntas (maior = melhor)."""
    return CoherenceModel(
        model=modelo, texts=textos, dictionary=dicionario, coherence="c_v", processes=1
    ).get_coherence()


def escolher_modelo(corpus, dicionario, textos, valores_k, ao_progresso=None):
    """Treina um modelo para cada (k, semente) e devolve o de maior coerência.

    Devolve (melhor_modelo, k, coerência, {k: melhor coerência obtida com esse k}).
    """
    melhor, melhor_k, melhor_nota = None, None, -1.0
    notas_por_k = {}
    combinacoes = [(k, s) for k in valores_k for s in config.SEMENTES]
    for i, (k, semente) in enumerate(combinacoes, start=1):
        modelo = treinar_lda(corpus, dicionario, k, semente)
        nota = coerencia(modelo, textos, dicionario)
        notas_por_k[k] = max(nota, notas_por_k.get(k, -1.0))
        if nota > melhor_nota:
            melhor, melhor_k, melhor_nota = modelo, k, nota
        if ao_progresso:
            ao_progresso(i, len(combinacoes))
    for k, nota in notas_por_k.items():
        print(f"  k = {k:2d}  melhor coerência = {nota:.4f}")
    return melhor, melhor_k, melhor_nota, notas_por_k


def treinar(k: int | None = config.NUM_TOPICOS, pasta=config.PASTA_EXEMPLOS, ao_progresso=None) -> dict:
    """Executa a etapa completa e salva tudo em modelo/. Devolve um resumo."""
    documentos = carregar_pasta(pasta)
    textos, bigramas = preprocessar_corpus(documentos)
    dicionario = criar_dicionario(textos)
    corpus = [dicionario.doc2bow(texto) for texto in textos]
    print(f"{len(documentos)} documentos | vocabulário de {len(dicionario)} palavras")

    valores_k = list(config.FAIXA_TOPICOS) if k is None else [k]
    print(f"Treinando {len(valores_k) * len(config.SEMENTES)} modelos (k = {valores_k}, "
          f"{len(config.SEMENTES)} sementes cada)...")
    modelo, k, nota_final, notas = escolher_modelo(corpus, dicionario, textos, valores_k, ao_progresso)
    print(f"Modelo escolhido: k = {k}, coerência = {nota_final:.4f}")

    config.PASTA_MODELO.mkdir(exist_ok=True)
    modelo.save(str(config.PASTA_MODELO / "lda.model"))
    dicionario.save(str(config.PASTA_MODELO / "dicionario.dict"))
    bigramas.save(str(config.PASTA_MODELO / "bigramas.phr"))
    resumo = {
        "k": k,
        "coerencia": float(nota_final),
        "coerencia_por_k": {k_: float(v) for k_, v in notas.items()},
        "documentos": list(documentos),
        "vocabulario": len(dicionario),
        "textos": textos,
    }
    (config.PASTA_MODELO / "corpus.json").write_text(
        json.dumps(resumo, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Salvo em {config.PASTA_MODELO}/")
    return resumo


def carregar_modelo() -> dict:
    """Carrega o que foi salvo pelo treino (usado pelas etapas seguintes)."""
    from gensim.models.phrases import Phraser

    pasta = config.PASTA_MODELO
    if not (pasta / "lda.model").exists():
        raise FileNotFoundError("Modelo não encontrado. Rode antes: python etapa3_treinamento.py")
    salvo = json.loads((pasta / "corpus.json").read_text(encoding="utf-8"))
    dicionario = Dictionary.load(str(pasta / "dicionario.dict"))
    return {
        "lda": LdaModel.load(str(pasta / "lda.model")),
        "dicionario": dicionario,
        "bigramas": Phraser.load(str(pasta / "bigramas.phr")),
        "documentos": salvo["documentos"],
        "textos": salvo["textos"],
        "corpus": [dicionario.doc2bow(texto) for texto in salvo["textos"]],
        "k": salvo["k"],
        "coerencia": salvo["coerencia"],
        "coerencia_por_k": {int(k): v for k, v in salvo["coerencia_por_k"].items()},
    }


if __name__ == "__main__":
    argumento = sys.argv[1] if len(sys.argv) > 1 else None
    if argumento is None:
        treinar(config.NUM_TOPICOS)
    else:
        treinar(None if argumento == "auto" else int(argumento))
