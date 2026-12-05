"""ETAPA 2 — Pré-processamento.

Transforma o texto bruto em uma lista de palavras "limpas" que o LDA consegue usar:
  1. minúsculas
  2. tokenização (separa em palavras, remove números e pontuação)
  3. remoção de stopwords (palavras comuns como "de", "que", "para")
  4. lematização (triângulos -> triângulo, elétrica -> elétrico)
  5. bigramas (palavras que aparecem juntas viram uma só: "lei_ohm")

Uso:  python etapa2_preprocessamento.py
"""
import re

import simplemma
from gensim.models.phrases import Phraser, Phrases

import config

TAMANHO_MINIMO = 3

# Correções: o lematizador às vezes confunde substantivos com verbos (quadrado -> quadrar)
CORRECOES = {
    "quadrado": "quadrado", "quadrados": "quadrado", "vargas": "vargas", "rio": "rio",
    "rios": "rio", "coroa": "coroa", "abo": "abo", "média": "média", "médias": "média",
    "mediana": "mediana", "seca": "seca", "secas": "seca", "dados": "dado",
}

_PADRAO_PALAVRA = re.compile(r"[a-záàâãéêíóôõúüç]+")


def carregar_stopwords() -> set[str]:
    linhas = config.ARQ_STOPWORDS.read_text(encoding="utf-8").splitlines()
    return {linha.strip() for linha in linhas if linha.strip() and not linha.startswith("#")}


STOPWORDS = carregar_stopwords()


def limpar(texto: str) -> list[str]:
    """Passos 1 a 4: minúsculas, tokenização, stopwords e lematização."""
    tokens = _PADRAO_PALAVRA.findall(texto.lower())
    palavras = []
    for token in tokens:
        if len(token) < TAMANHO_MINIMO or token in STOPWORDS:
            continue
        lema = CORRECOES.get(token) or simplemma.lemmatize(token, lang="pt").lower()
        if len(lema) >= TAMANHO_MINIMO and lema not in STOPWORDS:
            palavras.append(lema)
    return palavras


def treinar_bigramas(textos_limpos: list[list[str]]) -> Phraser:
    """Passo 5: aprende quais pares de palavras aparecem juntos com frequência."""
    return Phraser(Phrases(textos_limpos, min_count=2, threshold=5))


def preprocessar_corpus(documentos: dict[str, str]):
    """Pré-processa o corpus inteiro. Devolve (textos_processados, modelo_de_bigramas)."""
    textos_limpos = [limpar(texto) for texto in documentos.values()]
    bigramas = treinar_bigramas(textos_limpos)
    return [bigramas[texto] for texto in textos_limpos], bigramas


def preprocessar_documento(texto: str, bigramas: Phraser) -> list[str]:
    """Pré-processa um documento novo usando os bigramas aprendidos no treino."""
    return bigramas[limpar(texto)]


if __name__ == "__main__":
    from etapa1_extracao import carregar_pasta

    documentos = carregar_pasta()
    textos, _ = preprocessar_corpus(documentos)

    nome, original = next(iter(documentos.items()))
    print(f"Exemplo: {nome}\n")
    print("ANTES :", original[:300].replace("\n", " "), "...\n")
    print("DEPOIS:", " ".join(textos[0][:40]), "...\n")

    bigramas = sorted({p for t in textos for p in t if "_" in p})
    print(f"Bigramas encontrados ({len(bigramas)}):", ", ".join(bigramas))
