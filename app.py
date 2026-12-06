"""Interface web do projeto (Streamlit). Reúne as etapas 1 a 9 em uma única tela.

Uso:  streamlit run app.py
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from etapa1_extracao import extrair_texto
from etapa6_rotulagem import nome_topico
from etapa7_topicos_e_conteudos import (
    documentos_do_topico, exportar_csv, matriz_documento_topico, palavras_do_topico,
    topico_predominante_de_cada_documento,
)
from etapa8_analise_documento import analisar
from etapa9_visualizacao import gerar_visualizacao
from modelo_salvo import carregar_modelo, carregar_rotulos
from treinar import treinar

st.set_page_config(page_title="Modelagem de Tópicos ENEM", page_icon="📚", layout="wide")


@st.cache_resource
def carregar_modelo_e_rotulos():
    modelo = carregar_modelo()
    return modelo, carregar_rotulos(), matriz_documento_topico(modelo)


@st.cache_data
def visualizacao_html() -> str:
    return gerar_visualizacao()


def ler_upload(arquivo) -> str:
    sufixo = Path(arquivo.name).suffix
    with tempfile.NamedTemporaryFile(suffix=sufixo, delete=False) as tmp:
        tmp.write(arquivo.getvalue())
    try:
        return extrair_texto(tmp.name)
    finally:
        Path(tmp.name).unlink()


st.title("📚 Modelagem de Tópicos com LDA — ENEM")
st.caption("Grupo Skyfall · Descobre os tópicos predominantes de textos de estudo e os conteúdos de cada tópico")

# ---------------------------------------------------------------- barra lateral: treino
with st.sidebar:
    st.header("Treinar modelo")
    st.write(f"Corpus: `{config.PASTA_EXEMPLOS.relative_to(config.RAIZ)}`")
    modo = st.radio("Número de tópicos (k)", ["Um por pasta de assunto", "Automático (coerência)", "Fixo"])
    k = {"Um por pasta de assunto": None, "Automático (coerência)": "auto"}.get(modo)
    if modo == "Fixo":
        k = st.slider("k", 4, 20, 12)
    if st.button("Treinar", type="primary"):
        barra = st.progress(0.0, text="Treinando modelos...")
        treinar(k, ao_progresso=lambda i, total: barra.progress(i / total, text=f"Modelo {i}/{total}"))
        carregar_modelo_e_rotulos.clear()
        visualizacao_html.clear()
        st.success("Modelo treinado!")

try:
    modelo, rotulos, matriz = carregar_modelo_e_rotulos()
except FileNotFoundError:
    st.warning("Nenhum modelo treinado ainda. Use o botão **Treinar** na barra lateral.")
    st.stop()

lda = modelo["lda"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documentos", len(modelo["documentos"]))
c2.metric("Vocabulário", len(modelo["dicionario"]))
c3.metric("Tópicos (k)", modelo["k"])
c4.metric("Coerência C_v", f"{modelo['coerencia']:.3f}")

aba_analise, aba_topicos, aba_docs, aba_vis, aba_treino = st.tabs([
    "🔍 Analisar documento", "🧩 Tópicos e conteúdos", "📄 Documentos do corpus",
    "🗺️ Visualização", "📈 Escolha de k",
])

# ---------------------------------------------------------------- 1) tópicos de um texto
with aba_analise:
    st.subheader("Quais são os tópicos predominantes deste texto?")
    arquivo = st.file_uploader("Envie um arquivo", type=["txt", "pdf", "docx"])
    texto = st.text_area("...ou cole o texto aqui", height=150)
    if arquivo:
        texto = ler_upload(arquivo)
    if texto.strip():
        resultado = analisar(texto, modelo, rotulos)
        if not resultado["topicos"]:
            st.error("Nenhuma palavra do texto existe no vocabulário do modelo.")
        else:
            esquerda, direita = st.columns([3, 2])
            with esquerda:
                st.markdown("**Distribuição de tópicos**")
                grafico = pd.DataFrame(
                    {"Probabilidade": [p for _, p in resultado["topicos"]]},
                    index=[nome_topico(t, rotulos) for t, _ in resultado["topicos"]],
                )
                st.bar_chart(grafico, horizontal=True)
            with direita:
                materia, prob = resultado["materias"][0]
                t, p = resultado["topicos"][0]
                st.metric("Matéria predominante", materia, f"{prob:.0%}")
                st.metric("Assunto principal", rotulos[t]["assunto"], f"{p:.0%}")
                st.markdown("**Conteúdos parecidos para revisar**")
                for documento, similaridade in resultado["parecidos"]:
                    st.write(f"- `{documento}` ({similaridade:.0%})")

# ---------------------------------------------------------------- 2) conteúdos de cada tópico
with aba_topicos:
    st.subheader("Quais conteúdos são predominantes em cada tópico?")
    for t in range(lda.num_topics):
        with st.expander(nome_topico(t, rotulos), expanded=t == 0):
            esquerda, direita = st.columns(2)
            palavras = palavras_do_topico(lda, t)
            esquerda.markdown("**Palavras principais**")
            esquerda.bar_chart(
                pd.DataFrame({"Peso": [w for _, w in palavras]}, index=[p for p, _ in palavras]),
                horizontal=True,
            )
            direita.markdown("**Documentos predominantes**")
            direita.dataframe(
                documentos_do_topico(matriz, t).rename("Probabilidade").to_frame()
                .style.format("{:.1%}"),
                width="stretch",
            )

with aba_docs:
    st.subheader("Tópico predominante de cada documento do corpus")
    tabela = topico_predominante_de_cada_documento(matriz)
    tabela["topico"] = tabela["topico"].map(lambda t: nome_topico(t, rotulos))
    st.dataframe(tabela.style.format({"probabilidade": "{:.1%}"}), width="stretch", height=500)
    if st.button("Exportar CSVs para resultados/"):
        exportar_csv(modelo, rotulos, matriz)
        st.success(f"Salvo em {config.PASTA_RESULTADOS}")

with aba_vis:
    st.caption("pyLDAvis numera os tópicos a partir de 1 (Tópico 1 = T0).")
    st.iframe(visualizacao_html(), height=880)

with aba_treino:
    notas = modelo["coerencia_por_k"]
    if len(notas) > 1:
        st.markdown("Coerência C_v do melhor modelo para cada k (maior = tópicos mais coerentes)")
        st.line_chart(pd.Series(notas, name="Coerência").sort_index())
    else:
        st.info("O modelo atual foi treinado com k fixo. Marque 'Escolher k automaticamente' para comparar.")
