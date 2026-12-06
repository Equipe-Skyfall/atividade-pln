# Modelagem de Tópicos com LDA — ENEM (Grupo Skyfall)

Aplicação de modelagem de tópicos usando **LDA (Latent Dirichlet Allocation)** sobre trilhas de
conteúdo de estudo para o ENEM, ligada à nossa API, o **[CHATin](https://github.com/Equipe-Skyfall/chatin)**
(coach de estudos via chat com IA). Veja [Ligação com a API](#ligação-com-a-api-chatin).

Dado um conjunto de documentos (`.txt`, `.pdf`, `.docx`), a aplicação responde:

1. **Quais são os tópicos predominantes de um texto** (ex.: 62% Biologia/Genética, 25% Matemática/Estatística)
2. **Quais conteúdos são predominantes em cada tópico** (palavras principais e documentos mais representativos)

**Entrega:**
- **Fontes:** este repositório.
- **Apresentação** (como funciona): [apresentacao/Apresentacao_LDA_Skyfall.pptx](apresentacao/Apresentacao_LDA_Skyfall.pptx)
  e [.pdf](apresentacao/Apresentacao_LDA_Skyfall.pdf).
- **Como rodar** (instalação, uso e o que cada parte faz): [Como_Rodar_o_Projeto.pdf](Como_Rodar_o_Projeto.pdf).

## Como rodar

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python executar_tudo.py            # roda todas as etapas no terminal (≈30 s a 1 min, depende da CPU)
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

### Adicionar um assunto novo (ou mais documentos) e retreinar

**Pela página (mais rápido):** na seção **Adicionar conteúdo e retreinar**, preencha a matéria e o
assunto, arraste os documentos e clique em **Adicionar e retreinar** (≈25 a 60 s, depende da CPU). Não precisa reiniciar
o servidor. A página avisa se o assunto virou um tópico próprio.

Para testar: use os 8 artigos de `data/para_testar/Literatura - Modernismo/` com
Matéria = `Literatura`, Assunto = `Modernismo`. Depois analise `data/para_testar/analisar_modernismo.txt`
— antes do treino ele aparece como História; depois, como Literatura / Modernismo.

**Pelo terminal:** crie a pasta `data/exemplos/<Matéria>/<Assunto>/`, coloque os arquivos e rode:

```bash
python treinar.py
```

Cada pasta de assunto vira um tópico (k = número de pastas), então não é preciso mudar nada no código.
Use pelo menos 6 documentos por assunto: palavras que aparecem em menos de 5 documentos são descartadas.

**Desfazer** (voltar ao corpus e modelo do repositório):

```bash
git checkout -- modelo data/exemplos && git clean -fd data/exemplos
```

## Ligação com a API (CHATin)

O CHATin organiza todo o estudo por **matéria e tópico** dentro de um conjunto fixo de conteúdos do
ENEM. Esta aplicação descobre esses tópicos a partir dos textos e diz de qual tópico um texto novo
fala. Requisitos do CHATin que ela atende:

| Requisito do CHATin | Como a modelagem de tópicos ajuda |
|---|---|
| **RF3** – Reconhecimento automático de matéria e tópico | A mensagem ou conversa do aluno vira um texto, e a etapa 8 devolve a matéria e o tópico predominantes (ex.: Física / Eletricidade 85%). |
| **RF5** – Biblioteca de resumos | Cada resumo salvo pode ser classificado e agrupado por tópico, e o aluno vê "resumos parecidos" com o que está lendo. |
| **RF10** – Recomendação do próximo passo | Os "conteúdos parecidos" da etapa 8 sugerem o que revisar em seguida, dentro do mesmo tópico. |
| **RF12** – Matéria Didática | Mostra os conteúdos predominantes de cada tópico (etapa 7), na mesma organização Matéria / Assunto da apostila. |
| **RNF6 e RNF8** – Funcionar sem IA e gastar menos IA | O modelo roda localmente, sem chamar o Gemini: não gasta cota e continua funcionando se a IA estiver fora do ar. |

Como integrar: o backend do CHATin (FastAPI) pode chamar a rota `POST /analisar` desta aplicação, ou
importar `analisar()` de `etapa8_analise_documento.py` e carregar o modelo salvo em `modelo/`.

## Etapas (um arquivo por etapa)

| Etapa | Arquivo | O que faz |
|---|---|---|
| 0 | `etapa0_coleta.py` | Baixa artigos da Wikipédia PT para cada assunto → `data/exemplos/<Matéria>/<Assunto>/` |
| 1 | `etapa1_extracao.py` | Extrai o texto de arquivos `.txt`, `.pdf` e `.docx` (lê as subpastas) |
| 2 | `etapa2_preprocessamento.py` | Minúsculas, tokenização, stopwords, lematização e bigramas |
| 3 | `etapa3_bag_of_words.py` | Dicionário (palavra → id), filtro do vocabulário e bag-of-words |
| 4 | `etapa4_treino_lda.py` | Treina **um** modelo LDA (`LdaModel`) |
| 5 | `etapa5_escolha_do_modelo.py` | Define k, treina 24 modelos em paralelo e fica com o de maior coerência C_v |
| 6 | `etapa6_rotulagem.py` | Dá nome aos tópicos: cada tópico recebe o nome da pasta onde é mais forte |
| 7 | `etapa7_topicos_e_conteudos.py` | **Pergunta 2:** palavras e documentos predominantes de cada tópico; exporta CSVs |
| 8 | `etapa8_analise_documento.py` | **Pergunta 1:** tópicos predominantes de um documento novo |
| 9 | `etapa9_visualizacao.py` | Gera o mapa interativo de tópicos (pyLDAvis) |
| — | `treinar.py` | Treino completo: chama as etapas 1 a 6 em ordem e salva em `modelo/` |
| — | `modelo_salvo.py` | Grava e lê o modelo e os rótulos da pasta `modelo/` |
| — | `config.py` | Todos os parâmetros (k, filtros, sementes, passes) |
| — | `api.py` + `web/index.html` | API (FastAPI) e página para analisar documentos e adicionar conteúdo |
| — | `app.py` | Painel Streamlit que reúne todas as etapas |

Cada etapa pode ser executada sozinha e mostra o que faz, por exemplo:
`python etapa3_bag_of_words.py` ou `python etapa8_analise_documento.py meu_resumo.pdf`.

## Onde está cada coisa no código

| Pergunta | Arquivo → função |
|---|---|
| Onde os arquivos pdf/docx/txt são lidos? | `etapa1_extracao.py` → `ler_pdf`, `ler_docx`, `ler_txt`, `extrair_texto` |
| Onde as matérias/assuntos vêm das pastas? | `etapa1_extracao.py` → `listar_assuntos` |
| Onde é a tokenização? | `etapa2_preprocessamento.py` → `tokenizar` |
| Onde removem as stopwords? | `etapa2_preprocessamento.py` → `remover_stopwords` (lista em `stopwords_pt.txt`) |
| Onde é a lematização? | `etapa2_preprocessamento.py` → `lematizar` (correções em `CORRECOES`) |
| Onde são os bigramas? | `etapa2_preprocessamento.py` → `encontrar_bigramas` |
| Onde é o bag-of-words? | `etapa3_bag_of_words.py` → `texto_para_bag_of_words` (usa `doc2bow`) |
| Onde é o dicionário / vocabulário? | `etapa3_bag_of_words.py` → `criar_dicionario`, `filtrar_vocabulario` |
| Onde o LDA é treinado? | `etapa4_treino_lda.py` → `treinar_lda` (chamada ao `LdaModel`) |
| Onde se escolhe o número de tópicos (k)? | `etapa5_escolha_do_modelo.py` → `valores_de_k` (e `NUM_TOPICOS` em `config.py`) |
| Onde se calcula a coerência? | `etapa5_escolha_do_modelo.py` → `calcular_coerencia` |
| Onde se escolhe o melhor modelo (sementes)? | `etapa5_escolha_do_modelo.py` → `escolher_melhor_modelo` |
| Onde os tópicos ganham nome? | `etapa6_rotulagem.py` → `forca_do_topico_em_cada_pasta`, `rotular_topicos` |
| Palavras principais de cada tópico? | `etapa7_topicos_e_conteudos.py` → `palavras_do_topico` |
| Documentos predominantes de cada tópico? | `etapa7_topicos_e_conteudos.py` → `documentos_do_topico` |
| Tópicos de um documento novo? | `etapa8_analise_documento.py` → `topicos_do_texto` |
| Matéria predominante? | `etapa8_analise_documento.py` → `somar_por_materia` |
| Conteúdos parecidos (Hellinger)? | `etapa8_analise_documento.py` → `documentos_parecidos` |
| Onde o modelo é salvo/carregado? | `modelo_salvo.py` → `salvar_modelo`, `carregar_modelo` |
| O treino inteiro em sequência? | `treinar.py` → `treinar` |
| O botão "Adicionar e retreinar"? | `api.py` → `rota_treinar` (salva os arquivos e chama `treinar`) |
| O botão "Analisar"? | `api.py` → `rota_analisar` (chama `analisar` da etapa 8) |

## Como funciona o LDA (resumo para a apresentação)

- O LDA supõe que **cada documento é uma mistura de tópicos** e **cada tópico é uma mistura de palavras**.
- Ele recebe só as contagens de palavras (bag-of-words) e descobre os tópicos sozinho (**não supervisionado**).
- Resultado: para cada documento, a probabilidade de cada tópico; para cada tópico, o peso de cada palavra.
- O LDA não sabe o *nome* dos tópicos. O treino **não usa** as pastas; só depois, na etapa 6, cada
  tópico recebe o nome da pasta de assunto em que ele é mais forte (maior probabilidade média
  nos documentos daquela pasta). Ex.: o tópico {corrente, resistência, circuito} ocupa ~80% dos
  documentos de Física/Eletricidade → "Física / Eletricidade".

### Decisões importantes

- **Filtro de vocabulário:** palavras em menos de 5 documentos ou em mais de 40% deles são removidas.
  Sem isso, palavras raras de artigos longos "puxavam" tópicos sem sentido.
- **Várias sementes, em paralelo:** o LDA começa de um ponto aleatório e pode cair em soluções ruins.
  Treinamos 24 modelos (um por semente, em paralelo nos núcleos da CPU, ≈20 a 45 s) e ficamos com o de
  maior **coerência C_v**. Nos testes, os modelos de maior coerência foram os de tópicos mais puros.
- **Escolha de k:** com `python treinar.py auto` testamos k = 6, 8, …, 16. A coerência sobe
  até k ≈ 10 e depois fica praticamente estável (0,51–0,53), então qualquer k nessa faixa é razoável.
  Por isso usamos **k = número de pastas de assunto** (12), que está no platô. Assim, adicionar um
  assunto novo aumenta k automaticamente.
- **Coerência não é perfeita:** com 16 sementes encontramos um modelo de coerência um pouco maior, mas
  com tópicos piores (dois tópicos de clima). Por isso sempre conferimos as palavras dos tópicos.

## O LDA também gera embeddings

Um **embedding** é um vetor de números que representa um texto (ou uma palavra), de modo que
textos parecidos ficam com vetores próximos. O LDA produz exatamente isso para cada documento:

```
wiki_lei-de-ohm.txt -> [T0 0,00 | T1 0,03 | T2 0,00 | T3 0,10 | T4 0,14 | T5 0,07 | T6 0,00 | T7 0,44 | T8 0,00 | T9 0,00 | T10 0,20 | T11 0,02]
                                                                        ↑ Eletricidade           ↑ Mecânica
```

- É um vetor de **k = 12 dimensões**, uma por tópico, cujos valores somam 1.
- Diferente do Word2Vec (usado no CHATin para achar trilhas duplicadas), **cada dimensão tem
  significado**: é a fração do texto que fala de um tópico com nome (Física / Eletricidade).
- Os **"conteúdos parecidos"** da etapa 8 comparam esses vetores com a **distância de Hellinger**,
  própria para distribuições de probabilidade, no papel que a similaridade de cosseno tem nos
  embeddings de palavras.
- A matriz documento × tópico da etapa 7 (`resultados/documento_topico.csv`) é o conjunto de embeddings
  de todo o corpus.

## Resultados (k = 12, coerência C_v = 0,524)

- 11 dos 12 assuntos viraram um tópico próprio. Ecologia não: suas palavras (organismo, espécie,
  nitrogênio) se juntaram ao tópico de Química Orgânica. Limitação comum do LDA com poucos documentos.
  Um tópico (T0) é fraco e mistura palavras de vários assuntos.
- Documentos novos (`data/novos/`):
  - `exercicio_energia_conta_luz.pdf` → Física / Eletricidade 85%
  - `questao_genetica_probabilidade.txt` → Biologia/Genética 42% + Matemática/Probabilidade 35%
  - `resumo_industrializacao_cidades.docx` → Brasil Colônia 43% + Urbanização 39% + Era Vargas 17%
- Assunto novo adicionado pela página (8 artigos de Literatura / Modernismo, ≈25 a 60 s de treino): virou
  um tópico próprio, e um texto sobre a Semana de 22 passou de "História 73%" para
  "Literatura / Modernismo 52%".

## Limitações

- Corpus pequeno (108 documentos): o LDA funciona melhor com centenas ou milhares de textos.
- O lematizador às vezes erra (ex.: "quadrado" → "quadrar"); corrigimos os casos mais comuns em
  `CORRECOES` na etapa 2.
- Dois tópicos podem receber o nome da mesma pasta, e uma pasta pode ficar sem tópico; a etapa 6 e a
  página mostram quais assuntos ficaram sem tópico próprio. Os rótulos podem ser ajustados à mão
  em `modelo/rotulos.json`.

## Estrutura

```
data/exemplos/<Matéria>/<Assunto>/   corpus de treino (36 textos do grupo + 72 artigos da Wikipédia)
data/novos/         documentos para testar a análise (txt, pdf, docx)
data/para_testar/   documentos de Literatura/Modernismo para demonstrar a adição de um assunto
modelo/             modelo treinado (gerado por treinar.py)
resultados/         CSVs e visualização HTML (gerado pelas etapas 7 e 9)
config.py           parâmetros (número de tópicos, filtros, pastas)
treinar.py          treino completo (etapas 1 a 6)
stopwords_pt.txt    lista de palavras ignoradas
apresentacao/       slides da apresentação (.pptx e .pdf)
Como_Rodar_o_Projeto.pdf  guia de instalação e uso
```

## Referências

- BLEI, D. M.; NG, A. Y.; JORDAN, M. I. **Latent Dirichlet Allocation**. *Journal of Machine Learning
  Research*, v. 3, p. 993–1022, 2003. (o modelo LDA)
- HOFFMAN, M.; BACH, F.; BLEI, D. **Online Learning for Latent Dirichlet Allocation**. *NIPS*, 2010.
  (algoritmo usado pelo `LdaModel` do gensim)
- RÖDER, M.; BOTH, A.; HINNEBURG, A. **Exploring the Space of Topic Coherence Measures**. *WSDM*, 2015.
  (a coerência C_v usada para escolher o modelo)
- SIEVERT, C.; SHIRLEY, K. **LDAvis: A method for visualizing and interpreting topics**. *Workshop on
  Interactive Language Learning, Visualization, and Interfaces (ACL)*, 2014. (a visualização da etapa 9)
- MIKOLOV, T. et al. **Efficient Estimation of Word Representations in Vector Space**. 2013.
  (Word2Vec, para comparar com os vetores de tópicos)
- Bibliotecas: [gensim](https://radimrehurek.com/gensim/) (LDA, dicionário, bigramas, coerência),
  [simplemma](https://github.com/adbar/simplemma) (lematização), [pyLDAvis](https://github.com/bmabey/pyLDAvis),
  [pypdf](https://github.com/py-pdf/pypdf), [python-docx](https://github.com/python-openxml/python-docx),
  [FastAPI](https://fastapi.tiangolo.com/), [Streamlit](https://streamlit.io/).
- Corpus: 72 artigos da [Wikipédia em português](https://pt.wikipedia.org/), usados sob a licença
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.pt_BR) (o título de cada artigo é a
  primeira linha do arquivo `wiki_*.txt`), e 36 resumos escritos pelo grupo.
- API relacionada: [CHATin — Equipe Skyfall](https://github.com/Equipe-Skyfall/chatin).
