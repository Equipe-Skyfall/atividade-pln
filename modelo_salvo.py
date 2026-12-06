"""Gravação e leitura do modelo treinado na pasta modelo/.

  lda.model*        o modelo LDA (gensim)
  dicionario.dict   o vocabulário (palavra <-> id) da etapa 3
  bigramas.phr      os bigramas aprendidos na etapa 2
  corpus.json       documentos, textos pré-processados, k e coerência
  rotulos.json      nome de cada tópico (etapa 6) — pode ser corrigido à mão
"""
import json

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.models.phrases import Phraser

import config
from etapa3_bag_of_words import texto_para_bag_of_words

PASTA = config.PASTA_MODELO


def salvar_modelo(lda, dicionario, bigramas, documentos, textos, k, coerencia, coerencia_por_k) -> None:
    PASTA.mkdir(exist_ok=True)
    lda.save(str(PASTA / "lda.model"))
    dicionario.save(str(PASTA / "dicionario.dict"))
    bigramas.save(str(PASTA / "bigramas.phr"))
    resumo = {
        "k": k,
        "coerencia": float(coerencia),
        "coerencia_por_k": {k_: float(v) for k_, v in coerencia_por_k.items()},
        "documentos": list(documentos),
        "vocabulario": len(dicionario),
        "textos": textos,
    }
    (PASTA / "corpus.json").write_text(json.dumps(resumo, ensure_ascii=False), encoding="utf-8")


def carregar_modelo() -> dict:
    """Carrega o que foi salvo pelo treino (usado pelas etapas 6 a 9, pela API e pelo painel)."""
    if not (PASTA / "lda.model").exists():
        raise FileNotFoundError("Modelo não encontrado. Rode antes: python treinar.py")
    salvo = json.loads((PASTA / "corpus.json").read_text(encoding="utf-8"))
    dicionario = Dictionary.load(str(PASTA / "dicionario.dict"))
    return {
        "lda": LdaModel.load(str(PASTA / "lda.model")),
        "dicionario": dicionario,
        "bigramas": Phraser.load(str(PASTA / "bigramas.phr")),
        "documentos": salvo["documentos"],
        "textos": salvo["textos"],
        "corpus": [texto_para_bag_of_words(texto, dicionario) for texto in salvo["textos"]],
        "k": salvo["k"],
        "coerencia": salvo["coerencia"],
        "coerencia_por_k": {int(k): v for k, v in salvo["coerencia_por_k"].items()},
    }


def salvar_rotulos(rotulos: dict) -> None:
    (PASTA / "rotulos.json").write_text(json.dumps(rotulos, ensure_ascii=False, indent=2), encoding="utf-8")


def carregar_rotulos() -> dict[int, dict]:
    arquivo = PASTA / "rotulos.json"
    if not arquivo.exists():
        raise FileNotFoundError("Rótulos não encontrados. Rode antes: python treinar.py")
    return {int(t): r for t, r in json.loads(arquivo.read_text(encoding="utf-8")).items()}
