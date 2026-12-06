"""ETAPA 0 — Coleta de documentos (trilhas de conteúdo do ENEM).

Baixa artigos da Wikipédia em português para cada assunto do ENEM e salva como .txt
em data/exemplos/<Matéria>/<Assunto>/, junto com os textos de estudo escritos pelo grupo.
Para adicionar um assunto novo, basta incluir uma linha em ARTIGOS e rodar de novo.
Só precisa ser rodada uma vez (os arquivos já baixados são mantidos).

Uso:  python etapa0_coleta.py
"""
import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import config
from etapa1_extracao import listar_arquivos

API = "https://pt.wikipedia.org/w/api.php"
MAX_PALAVRAS = 1500          # limita artigos muito longos para equilibrar o corpus
SECOES_IGNORADAS = ("Ver também", "Referências", "Ligações externas", "Notas", "Bibliografia")

ARTIGOS = {
    ("Matemática", "Geometria"): [
        "Área", "Volume", "Teorema de Pitágoras", "Triângulo", "Cilindro", "Semelhança (geometria)",
    ],
    ("Matemática", "Probabilidade e Estatística"): [
        "Probabilidade", "Média", "Mediana (estatística)", "Moda (estatística)", "Desvio padrão", "Análise combinatória",
    ],
    ("Física", "Mecânica"): [
        "Cinemática", "Leis de Newton", "Movimento retilíneo uniforme", "Energia cinética", "Atrito",
        "Energia mecânica",
    ],
    ("Física", "Eletricidade"): [
        "Lei de Ohm", "Corrente elétrica", "Resistência elétrica", "Potência elétrica",
        "Circuito elétrico", "Gerador elétrico",
    ],
    ("Química", "Química Orgânica"): [
        "Química orgânica", "Hidrocarboneto", "Isomeria", "Álcool", "Petróleo", "Polímero",
    ],
    ("Química", "Estequiometria e Soluções"): [
        "Estequiometria", "Mol", "Massa molar", "Concentração", "Solução", "Reagente limitante",
    ],
    ("Biologia", "Ecologia"): [
        "Ecologia", "Cadeia alimentar", "Ciclo do carbono", "Ciclo do nitrogênio", "Eutrofização",
        "Relações ecológicas",
    ],
    ("Biologia", "Genética"): [
        "Genética", "Leis de Mendel", "DNA", "Alelo", "Sistema ABO", "Herança ligada ao sexo",
    ],
    ("História", "Brasil Colônia"): [
        "Brasil Colônia", "Ciclo do açúcar", "Capitanias do Brasil", "Quilombo dos Palmares",
        "Inconfidência Mineira", "Ciclo do ouro",
    ],
    ("História", "Era Vargas"): [
        "Era Vargas", "Estado Novo (Brasil)", "Revolução de 1930", "Getúlio Vargas",
        "Consolidação das Leis do Trabalho", "Revolução Constitucionalista de 1932",
    ],
    ("Geografia", "Urbanização"): [
        "Urbanização", "Êxodo rural", "Metrópole", "Conurbação", "Favela",
        "Região metropolitana",
    ],
    ("Geografia", "Clima"): [
        "Clima", "Clima do Brasil", "Massa de ar", "El Niño", "Efeito estufa", "Aquecimento global",
    ],
}


def baixar_artigo(titulo: str) -> str:
    parametros = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "redirects": 1, "format": "json", "titles": titulo,
    })
    pedido = urllib.request.Request(
        f"{API}?{parametros}", headers={"User-Agent": "ProjetoEscolarLDA/1.0 (Grupo Skyfall)"}
    )
    for tentativa in range(5):
        try:
            with urllib.request.urlopen(pedido, timeout=30) as resposta:
                paginas = json.load(resposta)["query"]["pages"]
            return next(iter(paginas.values())).get("extract", "")
        except urllib.error.HTTPError as erro:
            if erro.code != 429:       # 429 = muitas requisições: espera e tenta de novo
                raise
            time.sleep(5 * (tentativa + 1))
    return ""


def limpar_artigo(texto: str) -> str:
    """Corta as seções finais (referências etc.) e limita o tamanho."""
    for secao in SECOES_IGNORADAS:
        texto = re.split(rf"\n=+ {re.escape(secao)} =+\n", texto)[0]
    texto = re.sub(r"=+ (.+?) =+", r"\1", texto)   # remove marcações de título "== Seção =="
    texto = re.sub(r"\[?carece de fontes\??\]?", "", texto)
    return " ".join(texto.split()[:MAX_PALAVRAS])


def nome_arquivo(titulo: str) -> str:
    slug = unicodedata.normalize("NFKD", titulo).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    return f"wiki_{slug}.txt"


def coletar() -> None:
    config.PASTA_EXEMPLOS.mkdir(parents=True, exist_ok=True)
    novos = 0
    for (materia, assunto), titulos in ARTIGOS.items():
        for titulo in titulos:
            destino = config.PASTA_EXEMPLOS / materia / assunto / nome_arquivo(titulo)
            if destino.exists():
                continue
            texto = limpar_artigo(baixar_artigo(titulo))
            if len(texto.split()) < 100:
                print(f"  [ignorado] {titulo}: artigo não encontrado ou muito curto")
                continue
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_text(f"{titulo}\n{texto}", encoding="utf-8")
            print(f"  [ok] {materia}/{assunto}/{destino.name} ({len(texto.split())} palavras)")
            novos += 1
            time.sleep(2)    # respeita a API da Wikipédia
    total = len(listar_arquivos())
    print(f"\n{novos} artigos baixados. Corpus agora tem {total} documentos.")


if __name__ == "__main__":
    coletar()
