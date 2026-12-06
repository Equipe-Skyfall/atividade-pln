"""Configurações compartilhadas por todas as etapas do projeto."""
import os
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

EXTENSOES = {".txt", ".pdf", ".docx"}

# Parâmetros do LDA (etapas 4 e 5)
# Número de tópicos (k). None = um tópico por pasta de assunto em data/exemplos/<Matéria>/<Assunto>/.
# Testamos k = 6..16 pela coerência: ela fica quase igual entre 10 e 16, então usar o número de
# assuntos do corpus é uma escolha razoável e estável. Para testar outros valores:
#   python treinar.py auto     (escolhe pela coerência — etapa 5)
#   python treinar.py 14       (k fixo)
NUM_TOPICOS = None
FAIXA_TOPICOS = range(6, 17, 2)
PASSES = 80
ITERACOES = 400
# O LDA começa de um ponto aleatório e pode cair em soluções ruins (ótimos locais).
# Por isso treinamos com várias sementes e ficamos com o modelo de maior coerência.
SEMENTES = range(24)
PROCESSOS = os.cpu_count()  # modelos treinados em paralelo (um por núcleo da CPU)

# Filtro do vocabulário (etapa 3)
MIN_DOCS = 5                # palavra precisa aparecer em pelo menos 5 documentos
MAX_PROPORCAO = 0.4         # descarta palavras presentes em mais de 40% dos documentos

# Saída (etapa 7)
PALAVRAS_POR_TOPICO = 10
DOCS_POR_TOPICO = 5
