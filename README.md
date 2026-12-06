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

python executar_tudo.py            # roda todas as etapas no terminal (≈30 s)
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
assunto, arraste os documentos e clique em **Adicionar e retreinar** (≈25 s). Não precisa reiniciar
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
- O LDA não sabe o *nome* dos tópicos. O treino **não usa** as pastas; só depois, na etapa 4, cada
  tópico recebe o nome da pasta de assunto em que ele é mais forte (maior probabilidade média
  nos documentos daquela pasta). Ex.: o tópico {corrente, resistência, circuito} ocupa ~80% dos
  documentos de Física/Eletricidade → "Física / Eletricidade".

### Decisões importantes

- **Filtro de vocabulário:** palavras em menos de 5 documentos ou em mais de 40% deles são removidas.
  Sem isso, palavras raras de artigos longos "puxavam" tópicos sem sentido.
- **Várias sementes, em paralelo:** o LDA começa de um ponto aleatório e pode cair em soluções ruins.
  Treinamos 24 modelos (um por semente, em paralelo nos núcleos da CPU, ≈20 s) e ficamos com o de
  maior **coerência C_v**. Nos testes, os modelos de maior coerência foram os de tópicos mais puros.
- **Escolha de k:** com `python treinar.py auto` testamos k = 6, 8, …, 16. A coerência sobe
  até k ≈ 10 e depois fica praticamente estável (0,51–0,53), então qualquer k nessa faixa é razoável.
  Por isso usamos **k = número de pastas de assunto** (12), que está no platô. Assim, adicionar um
  assunto novo aumenta k automaticamente.
- **Coerência não é perfeita:** com 16 sementes encontramos um modelo de coerência um pouco maior, mas
  com tópicos piores (dois tópicos de clima). Por isso sempre conferimos as palavras dos tópicos.

## Resultados (k = 12, coerência C_v = 0,524)

- 11 dos 12 assuntos viraram um tópico próprio. Ecologia não: suas palavras (organismo, espécie,
  nitrogênio) se juntaram ao tópico de Química Orgânica. Limitação comum do LDA com poucos documentos.
  Um tópico (T0) é fraco e mistura palavras de vários assuntos.
- Documentos novos (`data/novos/`):
  - `exercicio_energia_conta_luz.pdf` → Física / Eletricidade 85%
  - `questao_genetica_probabilidade.txt` → Biologia/Genética 42% + Matemática/Probabilidade 35%
  - `resumo_industrializacao_cidades.docx` → Brasil Colônia 43% + Urbanização 39% + Era Vargas 17%
- Assunto novo adicionado pela página (8 artigos de Literatura / Modernismo, ≈25 s de treino): virou
  um tópico próprio, e um texto sobre a Semana de 22 passou de "História 73%" para
  "Literatura / Modernismo 52%".

## Limitações

- Corpus pequeno (108 documentos): o LDA funciona melhor com centenas ou milhares de textos.
- O lematizador às vezes erra (ex.: "quadrado" → "quadrar"); corrigimos os casos mais comuns em
  `CORRECOES` na etapa 2.
- Dois tópicos podem receber o nome da mesma pasta, e uma pasta pode ficar sem tópico; a etapa 4 e a
  página mostram quais assuntos ficaram sem tópico próprio. Os rótulos podem ser ajustados à mão
  em `modelo/rotulos.json`.

## Estrutura

```
data/exemplos/<Matéria>/<Assunto>/   corpus de treino (36 textos do grupo + 72 artigos da Wikipédia)
data/novos/         documentos para testar a análise (txt, pdf, docx)
data/para_testar/   documentos de Literatura/Modernismo para demonstrar a adição de um assunto
modelo/             modelo treinado (gerado por treinar.py)
resultados/         CSVs e visualização HTML (gerado pelas etapas 5/7)
config.py           parâmetros (número de tópicos, filtros, pastas)
treinar.py          treino completo (etapas 1 a 6)
stopwords_pt.txt    lista de palavras ignoradas
```
