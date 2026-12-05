"""Executa o pipeline completo, etapa por etapa (útil para a apresentação).

Uso:  python executar_tudo.py         (k de config.py = 12)
      python executar_tudo.py auto    (testa vários k, ≈4 min)
"""
import subprocess
import sys

ETAPAS = [
    ("Etapa 0 — Coleta de documentos", ["etapa0_coleta.py"]),
    ("Etapa 1 — Extração de texto", ["etapa1_extracao.py"]),
    ("Etapa 2 — Pré-processamento", ["etapa2_preprocessamento.py"]),
    ("Etapa 3 — Treinamento do LDA", ["etapa3_treinamento.py", *sys.argv[1:2]]),
    ("Etapa 4 — Rotulagem dos tópicos", ["etapa4_rotulagem.py"]),
    ("Etapa 5 — Tópicos e conteúdos predominantes", ["etapa5_topicos_documentos.py"]),
    ("Etapa 6 — Análise de documentos novos", ["etapa6_analise.py"]),
    ("Etapa 7 — Visualização", ["etapa7_visualizacao.py"]),
]

for titulo, comando in ETAPAS:
    print(f"\n{'#' * 70}\n# {titulo}\n{'#' * 70}")
    subprocess.run([sys.executable, *comando], check=True)
