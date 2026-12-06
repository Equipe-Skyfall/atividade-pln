"""ETAPA 1 — Extração de texto.

Lê arquivos .txt, .pdf e .docx e devolve o texto puro de cada um.
O corpus fica organizado em pastas:  data/exemplos/<Matéria>/<Assunto>/arquivos

Uso:  python etapa1_extracao.py [pasta]
"""
import sys
from pathlib import Path

from docx import Document
from pypdf import PdfReader

import config


def ler_txt(caminho: Path) -> str:
    for codificacao in ("utf-8", "latin-1"):
        try:
            return caminho.read_text(encoding=codificacao)
        except UnicodeDecodeError:
            continue
    return caminho.read_text(encoding="utf-8", errors="ignore")


def ler_pdf(caminho: Path) -> str:
    leitor = PdfReader(caminho)
    return "\n".join(pagina.extract_text() or "" for pagina in leitor.pages)


def ler_docx(caminho: Path) -> str:
    documento = Document(caminho)
    return "\n".join(paragrafo.text for paragrafo in documento.paragraphs)


LEITORES = {".txt": ler_txt, ".pdf": ler_pdf, ".docx": ler_docx}


def extrair_texto(caminho) -> str:
    """Escolhe o leitor de acordo com a extensão do arquivo."""
    caminho = Path(caminho)
    extensao = caminho.suffix.lower()
    if extensao not in LEITORES:
        raise ValueError(f"Formato não suportado: {extensao} (use txt, pdf ou docx)")
    return LEITORES[extensao](caminho)


def listar_arquivos(pasta=config.PASTA_EXEMPLOS) -> list[Path]:
    return sorted(a for a in Path(pasta).rglob("*") if a.is_file() and a.suffix.lower() in config.EXTENSOES)


def ler_pasta(pasta=config.PASTA_EXEMPLOS) -> dict[str, str]:
    """Extrai o texto de todos os arquivos da pasta e subpastas.
    Devolve {caminho_relativo: texto}, ex.: {"Física/Eletricidade/wiki_lei-de-ohm.txt": "..."}"""
    return {a.relative_to(pasta).as_posix(): extrair_texto(a) for a in listar_arquivos(pasta)}


def listar_assuntos(pasta=config.PASTA_EXEMPLOS) -> dict[tuple[str, str], int]:
    """{(matéria, assunto): número de documentos} a partir das pastas do corpus."""
    assuntos = {}
    for arquivo in listar_arquivos(pasta):
        partes = arquivo.relative_to(pasta).parts
        if len(partes) >= 3:
            chave = (partes[0], partes[1])
            assuntos[chave] = assuntos.get(chave, 0) + 1
    return assuntos


if __name__ == "__main__":
    pasta = sys.argv[1] if len(sys.argv) > 1 else config.PASTA_EXEMPLOS
    documentos = ler_pasta(pasta)
    print(f"{len(documentos)} documentos extraídos de {pasta}\n")
    for nome, texto in documentos.items():
        print(f"- {nome:60s} {len(texto.split()):5d} palavras")
    assuntos = listar_assuntos(pasta)
    if assuntos:
        print(f"\n{len(assuntos)} assuntos (pastas):")
        for (materia, assunto), n in assuntos.items():
            aviso = "" if n >= config.MIN_DOCS else f"  <- poucos documentos (mínimo {config.MIN_DOCS})"
            print(f"  {materia} / {assunto}: {n} documentos{aviso}")
