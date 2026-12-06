"""API + página web para testar o modelo e adicionar conteúdo novo.

Uso:  uvicorn api:app        e abra http://localhost:8000

Rotas:
  GET  /             página web (web/index.html)
  POST /analisar     recebe um arquivo (txt, pdf, docx) ou texto e devolve os tópicos predominantes
  GET  /topicos      lista os tópicos com palavras e documentos predominantes
  GET  /assuntos     lista as pastas de assunto do corpus (matéria, assunto, nº de documentos)
  POST /treinar      salva arquivos novos em data/exemplos/<Matéria>/<Assunto>/ e retreina o modelo
"""
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import config
from etapa1_extracao import extrair_texto, listar_assuntos
from etapa6_rotulagem import assuntos_sem_topico
from etapa7_topicos_e_conteudos import documentos_do_topico, matriz_documento_topico, palavras_do_topico
from etapa8_analise_documento import analisar
from modelo_salvo import carregar_modelo, carregar_rotulos
from treinar import treinar

PALAVRAS_MINIMAS = 30      # arquivo com menos texto que isso (ex.: PDF escaneado) é recusado

app = FastAPI(title="Modelagem de Tópicos ENEM — Grupo Skyfall")
estado = {}
trava_treino = threading.Lock()


def recarregar_modelo() -> None:
    """Carrega o modelo salvo em modelo/ (no início e depois de cada treino)."""
    estado["modelo"] = carregar_modelo()
    estado["rotulos"] = carregar_rotulos()
    estado["matriz"] = matriz_documento_topico(estado["modelo"])


recarregar_modelo()


def topico_json(t: int, prob: float | None = None) -> dict:
    dados = {"id": t, **{k: estado["rotulos"][t][k] for k in ("materia", "assunto")}}
    if prob is not None:
        dados["probabilidade"] = round(float(prob), 4)
    return dados


async def ler_arquivo(arquivo: UploadFile) -> tuple[bytes, str]:
    """Lê o upload, valida o formato e extrai o texto. Devolve (conteúdo, texto)."""
    sufixo = Path(arquivo.filename).suffix.lower()
    if sufixo not in config.EXTENSOES:
        raise HTTPException(400, f"{arquivo.filename}: formato não suportado. Use txt, pdf ou docx.")
    conteudo = await arquivo.read()
    with tempfile.NamedTemporaryFile(suffix=sufixo, delete=False) as tmp:
        tmp.write(conteudo)
    try:
        return conteudo, extrair_texto(tmp.name)
    except Exception as erro:
        raise HTTPException(400, f"{arquivo.filename}: não foi possível ler o arquivo ({erro})")
    finally:
        Path(tmp.name).unlink()


def validar_nome_de_pasta(valor: str, campo: str) -> str:
    valor = " ".join(valor.split())
    if not valor or any(c in valor for c in '/\\:*?"<>|') or valor.startswith("."):
        raise HTTPException(400, f"{campo} inválido: use apenas letras, números e espaços.")
    return valor


@app.get("/")
def pagina():
    return FileResponse(config.RAIZ / "web" / "index.html")


@app.post("/analisar")
async def rota_analisar(arquivo: UploadFile | None = File(None), texto: str = Form("")):
    nome = "texto colado"
    if arquivo and arquivo.filename:
        nome = arquivo.filename
        _, texto = await ler_arquivo(arquivo)
    if not texto.strip():
        raise HTTPException(400, "Envie um arquivo ou cole um texto.")

    resultado = analisar(texto, estado["modelo"], estado["rotulos"])
    if not resultado["topicos"]:
        raise HTTPException(422, "Nenhuma palavra do texto existe no vocabulário do modelo.")

    t_principal = resultado["topicos"][0][0]
    return {
        "documento": nome,
        "palavras": len(texto.split()),
        "trecho": texto[:300],
        "materia_predominante": {
            "nome": resultado["materias"][0][0],
            "probabilidade": round(float(resultado["materias"][0][1]), 4),
        },
        "sugestao_estudo": topico_json(t_principal),
        "topicos": [topico_json(t, p) for t, p in resultado["topicos"] if p >= 0.02],
        "materias": [{"nome": m, "probabilidade": round(float(p), 4)} for m, p in resultado["materias"]],
        "parecidos": [{"documento": d, "similaridade": round(float(s), 4)} for d, s in resultado["parecidos"]],
    }


@app.get("/topicos")
def rota_topicos():
    modelo, matriz = estado["modelo"], estado["matriz"]
    lda = modelo["lda"]
    return {
        "k": modelo["k"],
        "coerencia": round(float(modelo["coerencia"]), 4),
        "documentos": len(modelo["documentos"]),
        "sem_topico": [{"materia": m, "assunto": a} for m, a in assuntos_sem_topico(modelo, estado["rotulos"])],
        "topicos": [
            {
                **topico_json(t),
                "palavras": [p for p, _ in palavras_do_topico(lda, t)],
                "documentos": [
                    {"documento": d, "probabilidade": round(float(p), 4)}
                    for d, p in documentos_do_topico(matriz, t).items()
                ],
            }
            for t in range(lda.num_topics)
        ],
    }


@app.get("/assuntos")
def rota_assuntos():
    return [
        {"materia": m, "assunto": a, "documentos": n}
        for (m, a), n in sorted(listar_assuntos().items())
    ]


@app.post("/treinar")
async def rota_treinar(
    materia: str = Form(""),
    assunto: str = Form(""),
    arquivos: list[UploadFile] = File(default=[]),
):
    arquivos = [a for a in arquivos if a.filename]
    salvos = []
    if arquivos:
        pasta = config.PASTA_EXEMPLOS / validar_nome_de_pasta(materia, "Matéria") / validar_nome_de_pasta(assunto, "Assunto")
        lidos = []
        for arquivo in arquivos:            # valida todos antes de salvar qualquer um
            conteudo, texto = await ler_arquivo(arquivo)
            if len(texto.split()) < PALAVRAS_MINIMAS:
                raise HTTPException(400, f"{arquivo.filename}: quase nenhum texto encontrado "
                                         "(PDF escaneado como imagem?).")
            lidos.append((Path(arquivo.filename).name, conteudo))
        pasta.mkdir(parents=True, exist_ok=True)
        for nome, conteudo in lidos:
            destino = pasta / nome
            n = 2
            while destino.exists():         # não sobrescreve arquivos com o mesmo nome
                destino = pasta / f"{Path(nome).stem}_{n}{Path(nome).suffix}"
                n += 1
            destino.write_bytes(conteudo)
            salvos.append(destino.relative_to(config.PASTA_EXEMPLOS).as_posix())

    if not trava_treino.acquire(blocking=False):
        raise HTTPException(409, "Já existe um treino em andamento. Aguarde.")
    try:
        inicio = time.time()
        treinar(config.NUM_TOPICOS)                      # etapas 1 a 6 (k = número de pastas)
        recarregar_modelo()
        segundos = time.time() - inicio
    finally:
        trava_treino.release()

    modelo, rotulos = estado["modelo"], estado["rotulos"]
    alvo = (" ".join(materia.split()), " ".join(assunto.split()))
    topicos_alvo = [t for t, r in rotulos.items() if (r["materia"], r["assunto"]) == alvo]
    total_alvo = listar_assuntos().get(alvo, 0)
    return {
        "salvos": salvos,
        "segundos": round(segundos, 1),
        "k": modelo["k"],
        "coerencia": round(float(modelo["coerencia"]), 4),
        "documentos": len(modelo["documentos"]),
        "assunto": {
            "materia": alvo[0], "assunto": alvo[1], "documentos": total_alvo,
            "topicos": [
                {**topico_json(t), "palavras": [p for p, _ in palavras_do_topico(modelo["lda"], t)]}
                for t in topicos_alvo
            ],
        } if arquivos else None,
        "sem_topico": [{"materia": m, "assunto": a} for m, a in assuntos_sem_topico(modelo, rotulos)],
    }
