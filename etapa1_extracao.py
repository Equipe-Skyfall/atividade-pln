"""ETAPA 1 — Extração de texto.

Lê arquivos .txt, .pdf e .docx e devolve o texto puro de cada um.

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


def carregar_pasta(pasta=config.PASTA_EXEMPLOS) -> dict[str, str]:
    """Extrai o texto de todos os arquivos suportados da pasta: {nome_arquivo: texto}."""
    documentos = {}
    for arquivo in sorted(Path(pasta).iterdir()):
        if arquivo.suffix.lower() in config.EXTENSOES:
            documentos[arquivo.name] = extrair_texto(arquivo)
    return documentos


if __name__ == "__main__":
    pasta = sys.argv[1] if len(sys.argv) > 1 else config.PASTA_EXEMPLOS
    documentos = carregar_pasta(pasta)
    print(f"{len(documentos)} documentos extraídos de {pasta}\n")
    for nome, texto in documentos.items():
        print(f"- {nome:45s} {len(texto.split()):4d} palavras | {texto[:60].strip()!r}...")
