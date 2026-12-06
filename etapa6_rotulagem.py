"""ETAPA 6 — Rotulagem: dar nome (matéria / assunto) a cada tópico.

O LDA é não supervisionado: ele encontra grupos de palavras, mas não sabe que o
grupo {área, base, altura, triângulo} é "Matemática / Geometria".
O treino NÃO usa as pastas do corpus; elas só são usadas aqui, depois, para dar nome aos tópicos:

  para cada tópico t e cada pasta de assunto p:
      força(t, p) = média da probabilidade de t nos documentos da pasta p
  o tópico recebe o nome da pasta onde ele é mais forte.

Ex.: o tópico com {corrente, resistência, circuito} ocupa ~80% dos documentos de
Física/Eletricidade e quase nada nas outras pastas -> "Física / Eletricidade".

  -> forca_do_topico_em_cada_pasta()  calcula a tabela tópico x pasta
  -> rotular_topicos()                escolhe a pasta mais forte de cada tópico

Os rótulos ficam em modelo/rotulos.json e podem ser corrigidos à mão se necessário.

Uso:  python etapa6_rotulagem.py
"""
from collections import defaultdict

from modelo_salvo import carregar_modelo, salvar_rotulos

FORCA_MINIMA = 0.15     # abaixo disso o tópico não domina nenhuma pasta e fica "Indefinido"


def pasta_do_documento(nome: str) -> tuple[str, str] | None:
    """"Física/Eletricidade/wiki_lei-de-ohm.txt" -> ("Física", "Eletricidade")"""
    partes = nome.split("/")
    return (partes[0], partes[1]) if len(partes) >= 3 else None


def forca_do_topico_em_cada_pasta(modelo: dict) -> dict[int, dict[tuple[str, str], float]]:
    """{tópico: {(matéria, assunto): probabilidade média do tópico nos documentos da pasta}}"""
    lda = modelo["lda"]
    soma = defaultdict(lambda: defaultdict(float))
    contagem = defaultdict(int)
    for nome, bow in zip(modelo["documentos"], modelo["corpus"]):
        pasta = pasta_do_documento(nome)
        if pasta is None:
            continue
        contagem[pasta] += 1
        for t, prob in lda.get_document_topics(bow, minimum_probability=0):
            soma[t][pasta] += prob
    return {
        t: {pasta: soma[t][pasta] / contagem[pasta] for pasta in contagem}
        for t in range(lda.num_topics)
    }


def rotular_topicos(modelo: dict) -> dict[int, dict]:
    """{tópico: {"materia", "assunto", "forca"}}: cada tópico recebe o nome da pasta onde é mais forte."""
    rotulos = {}
    for t, forcas in forca_do_topico_em_cada_pasta(modelo).items():
        (materia, assunto), forca = max(forcas.items(), key=lambda item: item[1])
        if forca < FORCA_MINIMA:
            materia, assunto = "Indefinido", f"Tópico {t}"
        rotulos[t] = {"materia": materia, "assunto": assunto, "forca": round(float(forca), 4)}
    return rotulos


def nome_topico(t: int, rotulos: dict) -> str:
    return f"T{t} · {rotulos[t]['materia']} / {rotulos[t]['assunto']}"


def assuntos_sem_topico(modelo: dict, rotulos: dict) -> list[tuple[str, str]]:
    """Pastas que não viraram tópico próprio (o LDA juntou com outro assunto)."""
    rotulados = {(r["materia"], r["assunto"]) for r in rotulos.values()}
    pastas = {pasta_do_documento(n) for n in modelo["documentos"]} - {None}
    return sorted(pastas - rotulados)


if __name__ == "__main__":
    modelo = carregar_modelo()
    rotulos = rotular_topicos(modelo)
    salvar_rotulos(rotulos)
    lda = modelo["lda"]
    for t, rotulo in rotulos.items():
        palavras = ", ".join(p for p, _ in lda.show_topic(t, topn=6))
        print(f"{nome_topico(t, rotulos):48s} (força {rotulo['forca']:.0%})  [{palavras}]")
    faltando = assuntos_sem_topico(modelo, rotulos)
    if faltando:
        print("\nAssuntos sem tópico próprio:", "; ".join(f"{m} / {a}" for m, a in faltando))
