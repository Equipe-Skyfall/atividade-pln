"""ETAPA 2 — Pré-processamento.

Transforma o texto bruto em uma lista de palavras "limpas" que o LDA consegue usar:
  1. minúsculas                                                    -> tokenizar()
  2. tokenização (separa em palavras, remove números e pontuação)   -> tokenizar()
  3. remoção de stopwords (palavras comuns como "de", "que", "para") -> remover_stopwords()
  4. lematização (triângulos -> triângulo, elétrica -> elétrico)     -> lematizar()
  5. bigramas (palavras que aparecem juntas viram uma só: "lei_ohm") -> encontrar_bigramas()

Passos 1 a 4 juntos: limpar_texto(). Corpus de treino: preprocessar_corpus().
Documento novo (usa os bigramas salvos no treino): preprocessar_documento_novo().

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


def tokenizar(texto: str) -> list[str]:
    """Passos 1 e 2: minúsculas e separação em palavras (remove números, pontuação e palavras curtas)."""
    return [token for token in _PADRAO_PALAVRA.findall(texto.lower()) if len(token) >= TAMANHO_MINIMO]


def remover_stopwords(palavras: list[str]) -> list[str]:
    """Passo 3: remove palavras comuns que não indicam assunto ("de", "que", "para"...)."""
    return [palavra for palavra in palavras if palavra not in STOPWORDS]


def lematizar(palavra: str) -> str:
    """Passo 4: reduz a palavra à forma base (triângulos -> triângulo)."""
    return CORRECOES.get(palavra) or simplemma.lemmatize(palavra, lang="pt").lower()


def limpar_texto(texto: str) -> list[str]:
    """Passos 1 a 4 em sequência: texto bruto -> lista de palavras limpas."""
    palavras = remover_stopwords(tokenizar(texto))
    lemas = [lematizar(palavra) for palavra in palavras]
    # O lema pode virar stopword ou ficar curto (ex.: "foram" -> "ser"), então filtra de novo
    return [lema for lema in remover_stopwords(lemas) if len(lema) >= TAMANHO_MINIMO]


def encontrar_bigramas(textos_limpos: list[list[str]]) -> Phraser:
    """Passo 5: conta quais pares de palavras aparecem lado a lado com frequência no corpus
    (ex.: "getúlio" + "vargas") para depois juntá-los em uma palavra só ("getúlio_vargas").
    Não é o treino do LDA: só define quais palavras vão entrar no bag-of-words (etapa 3)."""
    return Phraser(Phrases(textos_limpos, min_count=2, threshold=5))


def preprocessar_corpus(documentos: dict[str, str]):
    """Passos 1 a 5 para o corpus de treino. Devolve (textos_processados, modelo_de_bigramas)."""
    textos_limpos = [limpar_texto(texto) for texto in documentos.values()]
    bigramas = encontrar_bigramas(textos_limpos)
    return [bigramas[texto] for texto in textos_limpos], bigramas


def preprocessar_documento_novo(texto: str, bigramas: Phraser) -> list[str]:
    """Pré-processa um documento novo usando os bigramas aprendidos no treino."""
    return bigramas[limpar_texto(texto)]


if __name__ == "__main__":
    from etapa1_extracao import ler_pasta

    documentos = ler_pasta()
    textos, _ = preprocessar_corpus(documentos)

    nome, original = next(iter(documentos.items()))
    print(f"Exemplo: {nome}\n")
    print("ANTES :", original[:300].replace("\n", " "), "...\n")
    print("DEPOIS:", " ".join(textos[0][:40]), "...\n")

    bigramas = sorted({p for t in textos for p in t if "_" in p})
    print(f"Bigramas encontrados ({len(bigramas)}):", ", ".join(bigramas))
