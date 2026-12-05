"""ETAPA 4 — Rotulagem dos tópicos.

O LDA é não supervisionado: ele encontra grupos de palavras, mas não sabe que o
grupo {área, base, altura, triângulo} é "Matemática / Geometria".
Aqui damos um nome a cada tópico comparando suas palavras principais com as
palavras-chave de cada assunto do ENEM (arquivo assuntos_enem.json).

  pontuação(assunto) = soma dos pesos das palavras do tópico que são palavras-chave do assunto

Os rótulos ficam em modelo/rotulos.json e podem ser corrigidos à mão se necessário.

Uso:  python etapa4_rotulagem.py
"""
import json

import simplemma

import config
from etapa3_treinamento import carregar_modelo

PALAVRAS_ANALISADAS = 30
PONTUACAO_MINIMA = 0.03     # abaixo disso o tópico fica "sem rótulo"


def carregar_assuntos() -> dict[tuple[str, str], set[str]]:
    """{(matéria, assunto): {palavras-chave lematizadas}}"""
    dados = json.loads(config.ARQ_ASSUNTOS.read_text(encoding="utf-8"))
    return {
        (materia, assunto): {simplemma.lemmatize(p, lang="pt") for p in palavras} | set(palavras)
        for materia, assuntos in dados.items()
        for assunto, palavras in assuntos.items()
    }


def pontuar(palavras_topico: list[tuple[str, float]], chaves: set[str]) -> float:
    # Bigramas ("energia_cinética") contam se qualquer parte for palavra-chave
    return sum(peso for palavra, peso in palavras_topico if chaves & set(palavra.split("_")))


def rotular(lda) -> dict[int, dict]:
    assuntos = carregar_assuntos()
    rotulos = {}
    for t in range(lda.num_topics):
        palavras = lda.show_topic(t, topn=PALAVRAS_ANALISADAS)
        notas = {chave: pontuar(palavras, chaves) for chave, chaves in assuntos.items()}
        (materia, assunto), nota = max(notas.items(), key=lambda item: item[1])
        if nota < PONTUACAO_MINIMA:
            materia, assunto = "Indefinido", f"Tópico {t}"
        rotulos[t] = {"materia": materia, "assunto": assunto, "pontuacao": round(float(nota), 4)}
    return rotulos


def salvar_rotulos(rotulos: dict) -> None:
    (config.PASTA_MODELO / "rotulos.json").write_text(
        json.dumps(rotulos, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def carregar_rotulos() -> dict[int, dict]:
    arquivo = config.PASTA_MODELO / "rotulos.json"
    if not arquivo.exists():
        raise FileNotFoundError("Rótulos não encontrados. Rode antes: python etapa4_rotulagem.py")
    return {int(t): r for t, r in json.loads(arquivo.read_text(encoding="utf-8")).items()}


def nome_topico(t: int, rotulos: dict) -> str:
    return f"T{t} · {rotulos[t]['materia']} / {rotulos[t]['assunto']}"


if __name__ == "__main__":
    lda = carregar_modelo()["lda"]
    rotulos = rotular(lda)
    salvar_rotulos(rotulos)
    for t, rotulo in rotulos.items():
        palavras = ", ".join(p for p, _ in lda.show_topic(t, topn=6))
        print(f"{nome_topico(t, rotulos):45s} (pontuação {rotulo['pontuacao']:.2f})  [{palavras}]")
