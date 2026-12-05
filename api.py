"""API + página web para testar o modelo enviando um documento.

Uso:  uvicorn api:app --reload        e abra http://localhost:8000

Rotas:
  GET  /             página para enviar arquivos (web/index.html)
  POST /analisar     recebe um arquivo (txt, pdf, docx) ou texto e devolve os tópicos predominantes
  GET  /topicos      lista os tópicos com palavras e documentos predominantes
"""
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

import config
from etapa1_extracao import extrair_texto
from etapa3_treinamento import carregar_modelo
from etapa4_rotulagem import carregar_rotulos
from etapa5_topicos_documentos import documentos_do_topico, matriz_documento_topico, palavras_do_topico
from etapa6_analise import analisar

app = FastAPI(title="Modelagem de Tópicos ENEM — Grupo Skyfall")

modelo = carregar_modelo()
rotulos = carregar_rotulos()
matriz = matriz_documento_topico(modelo)


def topico_json(t: int, prob: float | None = None) -> dict:
    dados = {"id": t, **{k: rotulos[t][k] for k in ("materia", "assunto")}}
    if prob is not None:
        dados["probabilidade"] = round(float(prob), 4)
    return dados


@app.get("/")
def pagina():
    return FileResponse(config.RAIZ / "web" / "index.html")


@app.post("/analisar")
async def rota_analisar(arquivo: UploadFile | None = File(None), texto: str = Form("")):
    nome = "texto colado"
    if arquivo and arquivo.filename:
        nome = arquivo.filename
        sufixo = Path(nome).suffix.lower()
        if sufixo not in config.EXTENSOES:
            raise HTTPException(400, f"Formato não suportado: {sufixo}. Use txt, pdf ou docx.")
        with tempfile.NamedTemporaryFile(suffix=sufixo, delete=False) as tmp:
            tmp.write(await arquivo.read())
        try:
            texto = extrair_texto(tmp.name)
        except Exception as erro:
            raise HTTPException(400, f"Não foi possível ler o arquivo: {erro}")
        finally:
            Path(tmp.name).unlink()

    if not texto.strip():
        raise HTTPException(400, "Envie um arquivo ou cole um texto.")

    resultado = analisar(texto, modelo, rotulos)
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
    lda = modelo["lda"]
    return [
        {
            **topico_json(t),
            "palavras": [p for p, _ in palavras_do_topico(lda, t)],
            "documentos": [
                {"documento": d, "probabilidade": round(float(p), 4)}
                for d, p in documentos_do_topico(matriz, t).items()
            ],
        }
        for t in range(lda.num_topics)
    ]
