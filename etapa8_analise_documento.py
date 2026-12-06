"""ETAPA 8 — Tópicos predominantes de um documento novo (1ª pergunta do trabalho).

Recebe um arquivo (txt, pdf ou docx) que o modelo nunca viu e responde:
  - quais são os tópicos predominantes do texto (com porcentagem)   -> topicos_do_texto()
  - a matéria predominante (soma dos tópicos de cada matéria)       -> somar_por_materia()
  - quais conteúdos do corpus são parecidos (sugestão de estudo)   -> documentos_parecidos()
Tudo junto: analisar()

Uso:  python etapa8_analise_documento.py data/novos/questao_genetica_probabilidade.txt
      python etapa8_analise_documento.py                      (analisa todos de data/novos/)
"""
import sys
from collections import defaultdict
from pathlib import Path

from gensim.matutils import hellinger

import config
from etapa1_extracao import extrair_texto
from etapa2_preprocessamento import preprocessar_documento_novo
from etapa3_bag_of_words import texto_para_bag_of_words
from etapa6_rotulagem import nome_topico
from modelo_salvo import carregar_modelo, carregar_rotulos

PROBABILIDADE_MINIMA = 0.10      # tópicos abaixo de 10% não são considerados predominantes


def topicos_do_texto(texto: str, modelo: dict) -> list[tuple[int, float]]:
    """Texto -> pré-processamento (etapa 2) -> bag-of-words (etapa 3) -> LDA -> [(tópico, prob.)], maior primeiro."""
    palavras = preprocessar_documento_novo(texto, modelo["bigramas"])
    bow = texto_para_bag_of_words(palavras, modelo["dicionario"])
    if not bow:
        return []
    distribuicao = modelo["lda"].get_document_topics(bow, minimum_probability=0)   # o LDA infere os tópicos
    return sorted(distribuicao, key=lambda item: item[1], reverse=True)


def somar_por_materia(distribuicao, rotulos) -> list[tuple[str, float]]:
    """Soma as probabilidades dos tópicos de cada matéria."""
    soma = defaultdict(float)
    for t, prob in distribuicao:
        soma[rotulos[t]["materia"]] += prob
    return sorted(soma.items(), key=lambda item: item[1], reverse=True)


def documentos_parecidos(distribuicao, modelo: dict, n: int = 3) -> list[tuple[str, float]]:
    """Compara a distribuição de tópicos com a de cada documento do corpus.
    Usa a distância de Hellinger (0 = idênticos, 1 = totalmente diferentes)."""
    lda = modelo["lda"]
    distancias = [
        (nome, hellinger(distribuicao, lda.get_document_topics(bow, minimum_probability=0)))
        for nome, bow in zip(modelo["documentos"], modelo["corpus"])
    ]
    return [(nome, 1 - d) for nome, d in sorted(distancias, key=lambda item: item[1])[:n]]


def analisar(texto: str, modelo: dict, rotulos: dict) -> dict:
    distribuicao = topicos_do_texto(texto, modelo)
    return {
        "topicos": distribuicao,
        "predominantes": [(t, p) for t, p in distribuicao if p >= PROBABILIDADE_MINIMA],
        "materias": somar_por_materia(distribuicao, rotulos) if distribuicao else [],
        "parecidos": documentos_parecidos(distribuicao, modelo) if distribuicao else [],
    }


def imprimir(nome: str, resultado: dict, rotulos: dict) -> None:
    print("=" * 70)
    print(f"Documento: {nome}")
    if not resultado["topicos"]:
        print("  Nenhuma palavra do vocabulário encontrada — não é possível analisar.")
        return
    print("\n  Tópicos predominantes:")
    for t, prob in resultado["predominantes"]:
        print(f"    {prob:6.1%}  {'█' * int(prob * 40):40s} {nome_topico(t, rotulos)}")
    materia, prob = resultado["materias"][0]
    t_principal = resultado["predominantes"][0][0] if resultado["predominantes"] else resultado["topicos"][0][0]
    print(f"\n  Matéria predominante: {materia} ({prob:.0%})")
    print(f"  Sugestão de estudo: {rotulos[t_principal]['materia']} — {rotulos[t_principal]['assunto']}")
    print("  Conteúdos parecidos para revisar:")
    for documento, similaridade in resultado["parecidos"]:
        print(f"    {similaridade:6.1%}  {documento}")


if __name__ == "__main__":
    modelo = carregar_modelo()
    rotulos = carregar_rotulos()
    arquivos = [Path(a) for a in sys.argv[1:]] or sorted(
        a for a in config.PASTA_NOVOS.iterdir() if a.suffix.lower() in config.EXTENSOES
    )
    for arquivo in arquivos:
        imprimir(arquivo.name, analisar(extrair_texto(arquivo), modelo, rotulos), rotulos)
