"""Configurações compartilhadas por todas as etapas do projeto."""
import warnings
from pathlib import Path

# Esconde avisos internos das bibliotecas para deixar a saída limpa na apresentação
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

RAIZ = Path(__file__).parent

# Pastas
PASTA_EXEMPLOS = RAIZ / "data" / "exemplos"      # corpus de treino (pdf, docx, txt)
PASTA_NOVOS = RAIZ / "data" / "novos"            # documentos para testar a análise
PASTA_MODELO = RAIZ / "modelo"                   # modelo LDA treinado
PASTA_RESULTADOS = RAIZ / "resultados"           # CSVs e visualização HTML

ARQ_STOPWORDS = RAIZ / "stopwords_pt.txt"
ARQ_ASSUNTOS = RAIZ / "assuntos_enem.json"

EXTENSOES = {".txt", ".pdf", ".docx"}

# Parâmetros do LDA
# A coerência fica quase igual entre k = 10 e 16; usamos 12 (um tópico por assunto do corpus).
# Para testar outros valores:  python etapa3_treinamento.py auto
NUM_TOPICOS = 12
FAIXA_TOPICOS = range(6, 17, 2)
PASSES = 80
ITERACOES = 400
# O LDA começa de um ponto aleatório e pode cair em soluções ruins (ótimos locais).
# Por isso treinamos com várias sementes e ficamos com o modelo de maior coerência.
SEMENTES = range(8)

# Filtro do vocabulário
MIN_DOCS = 5                # palavra precisa aparecer em pelo menos 5 documentos
MAX_PROPORCAO = 0.4         # descarta palavras presentes em mais de 40% dos documentos

# Saída
PALAVRAS_POR_TOPICO = 10
DOCS_POR_TOPICO = 5
