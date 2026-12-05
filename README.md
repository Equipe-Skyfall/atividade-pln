# Modelagem de Tópicos com LDA — ENEM (Grupo Skyfall)

Aplicação de modelagem de tópicos usando **LDA (Latent Dirichlet Allocation)** sobre trilhas de
conteúdo de estudo para o ENEM. Faz parte do agente que ajuda o aluno a estudar.

Dado um conjunto de documentos (`.txt`, `.pdf`, `.docx`), a aplicação responde:

1. **Quais são os tópicos predominantes de um texto** (ex.: 62% Biologia/Genética, 25% Matemática/Estatística)
2. **Quais conteúdos são predominantes em cada tópico** (palavras principais e documentos mais representativos)

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python executar_tudo.py            # roda todas as etapas no terminal (≈1 min)
uvicorn api:app                    # página de teste: http://localhost:8000
streamlit run app.py               # painel completo (treino, tópicos, visualização)
```

### Testar enviando um documento

Rode `uvicorn api:app` e abra **http://localhost:8000**. Arraste um arquivo `.txt`, `.pdf` ou `.docx`
(ou cole um texto) e clique em **Analisar**. A página mostra a matéria predominante, a sugestão de
estudo, a porcentagem de cada tópico e conteúdos parecidos do corpus. Embaixo estão os tópicos
aprendidos, com palavras e documentos predominantes de cada um.

A mesma análise está disponível como API (documentação automática em http://localhost:8000/docs):

```bash
curl -F "arquivo=@data/novos/exercicio_energia_conta_luz.pdf" http://localhost:8000/analisar
curl -F "texto=A corrente elétrica depende da tensão e da resistência" http://localhost:8000/analisar
curl http://localhost:8000/topicos
```

## Etapas (um arquivo por etapa)

| Etapa | Arquivo | O que faz |
|---|---|---|
| 0 | `etapa0_coleta.py` | Baixa artigos da Wikipédia PT para cada assunto do ENEM → `data/exemplos/` |
| 1 | `etapa1_extracao.py` | Extrai o texto de arquivos `.txt`, `.pdf` e `.docx` |
| 2 | `etapa2_preprocessamento.py` | Minúsculas, tokenização, stopwords, lematização e bigramas |
| 3 | `etapa3_treinamento.py` | Dicionário, bag-of-words, treino do LDA e escolha de k pela coerência C_v |
| 4 | `etapa4_rotulagem.py` | Dá nome aos tópicos (Matéria / Assunto) usando `assuntos_enem.json` |
| 5 | `etapa5_topicos_documentos.py` | Palavras e documentos predominantes de cada tópico; exporta CSVs |
| 6 | `etapa6_analise.py` | Analisa um documento novo: tópicos predominantes e sugestão de estudo |
| 7 | `etapa7_visualizacao.py` | Gera o mapa interativo de tópicos (pyLDAvis) |
| — | `api.py` + `web/index.html` | API (FastAPI) e página simples para enviar documentos |
| — | `app.py` | Painel Streamlit que reúne todas as etapas |

Cada etapa pode ser executada sozinha, por exemplo: `python etapa6_analise.py meu_resumo.pdf`.

## Como funciona o LDA (resumo para a apresentação)

- O LDA supõe que **cada documento é uma mistura de tópicos** e **cada tópico é uma mistura de palavras**.
- Ele recebe só as contagens de palavras (bag-of-words) e descobre os tópicos sozinho (**não supervisionado**).
- Resultado: para cada documento, a probabilidade de cada tópico; para cada tópico, o peso de cada palavra.
- O LDA não sabe o *nome* dos tópicos — por isso a etapa 4 compara as palavras de cada tópico com
  palavras-chave dos assuntos do ENEM para rotulá-los.

### Decisões importantes

- **Filtro de vocabulário:** palavras em menos de 5 documentos ou em mais de 40% deles são removidas.
  Sem isso, palavras raras de artigos longos "puxavam" tópicos sem sentido.
- **Várias sementes:** o LDA começa de um ponto aleatório e pode cair em soluções ruins. Treinamos
  8 modelos para cada k e ficamos com o de maior **coerência C_v**. Nos testes, a coerência
  acompanhou a qualidade real dos tópicos.
- **Escolha de k:** com `python etapa3_treinamento.py auto` testamos k = 6, 8, …, 16. A coerência sobe
  até k ≈ 10 e depois fica praticamente estável (0,51–0,53), então qualquer k nessa faixa é razoável.
  Usamos **k = 12**, que está no platô e corresponde ao número de assuntos do corpus.
- **Coerência não é perfeita:** com 16 sementes encontramos um modelo de coerência um pouco maior, mas
  com tópicos piores (dois tópicos de clima). Por isso sempre conferimos as palavras dos tópicos.

## Resultados (k = 12, coerência C_v = 0,513)

- 11 dos 12 tópicos correspondem claramente a um assunto do ENEM (Geometria, Probabilidade, Mecânica,
  Eletricidade, Genética, Ecologia, Urbanização, Clima, Brasil Colônia, Era Vargas, Estequiometria);
  o outro (T4) mistura palavras de vários assuntos.
- Química Orgânica não virou um tópico próprio: suas palavras (polímero, hidrocarboneto, petróleo)
  se espalharam por outros tópicos. Limitação comum do LDA com poucos documentos.
- Documentos novos (`data/novos/`):
  - `exercicio_energia_conta_luz.pdf` → Física: Eletricidade 62% + Mecânica 37%
  - `questao_genetica_probabilidade.txt` → Biologia/Genética 48% + Matemática/Probabilidade 38%
  - `resumo_industrializacao_cidades.docx` → mistura de Brasil Colônia, Urbanização e Era Vargas

## Limitações

- Corpus pequeno (108 documentos): o LDA funciona melhor com centenas ou milhares de textos.
- O lematizador às vezes erra (ex.: "quadrado" → "quadrar"); corrigimos os casos mais comuns em
  `CORRECOES` na etapa 2.
- A rotulagem depende das palavras-chave de `assuntos_enem.json`; os rótulos podem ser ajustados
  à mão em `modelo/rotulos.json`.

## Estrutura

```
data/exemplos/      corpus de treino (36 textos do grupo + 72 artigos da Wikipédia)
data/novos/         documentos para testar a análise (txt, pdf, docx)
modelo/             modelo treinado (gerado pela etapa 3/4)
resultados/         CSVs e visualização HTML (gerado pelas etapas 5/7)
config.py           parâmetros (número de tópicos, filtros, pastas)
stopwords_pt.txt    lista de palavras ignoradas
assuntos_enem.json  matérias, assuntos e palavras-chave usadas na rotulagem
```
