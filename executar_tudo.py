"""Executa o pipeline completo, etapa por etapa (útil para a apresentação).

Uso:  python executar_tudo.py         (k = número de pastas de assunto)
      python executar_tudo.py auto    (testa vários k, ≈4 min)
"""
import subprocess
import sys

ETAPAS = [
    ("Etapa 0 — Coleta de documentos", ["etapa0_coleta.py"]),
    ("Etapa 1 — Extração de texto", ["etapa1_extracao.py"]),
    ("Etapa 2 — Pré-processamento", ["etapa2_preprocessamento.py"]),
    ("Etapa 3 — Bag-of-words", ["etapa3_bag_of_words.py"]),
    ("Etapa 4 — Treino de um LDA (exemplo)", ["etapa4_treino_lda.py"]),
    ("Etapa 5 — Escolha do modelo (24 treinos) + etapa 6 — Rotulagem", ["etapa5_escolha_do_modelo.py", *sys.argv[1:2]]),
    ("Etapa 6 — Rotulagem dos tópicos", ["etapa6_rotulagem.py"]),
    ("Etapa 7 — Conteúdos predominantes em cada tópico", ["etapa7_topicos_e_conteudos.py"]),
    ("Etapa 8 — Tópicos predominantes de documentos novos", ["etapa8_analise_documento.py"]),
    ("Etapa 9 — Visualização", ["etapa9_visualizacao.py"]),
]

for titulo, comando in ETAPAS:
    print(f"\n{'#' * 70}\n# {titulo}\n{'#' * 70}", flush=True)
    subprocess.run([sys.executable, *comando], check=True)
