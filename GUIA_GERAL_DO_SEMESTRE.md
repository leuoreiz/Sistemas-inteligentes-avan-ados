# Guia Geral do Semestre — Sistemas Inteligentes Avançados

Material de estudo unificado das 7 aulas. Cada seção descreve o que tem na pasta, qual o assunto novo daquela aula e mostra os trechos importantes com referência **arquivo:linha**.

> **Como ler este guia:** Cada referência está no formato `[arquivo](pasta/arquivo#Llinha)` ou `pasta/arquivo:linha`. Vá direto à linha citada para ver o código original com o comentário do professor / da aula.

---

## Mapa do semestre em 1 minuto

| Pasta | Tema central | O que entrou de novo |
|---|---|---|
| `aula 01&02` | **Pré-processamento**: por que e como | MinMax, One-Hot, Label Encoding, `pickle` |
| `aula03` | **Refatoração** do pré-processamento em pandas puro | Reusar/reverter normalizadores, alinhar nova instância à estrutura do treino |
| `aula4Clustes` | **Início da clusterização** (KMeans) | Pipeline de clustering, `KMeans`, hiperparâmetro `k`, `cdist`, distorção |
| `aula5clusters` | **Cotovelo automático** + descritor | Acha o `k` ótimo via distância ponto-reta, descreve cada cluster desnormalizando os centróides |
| `aula6clusters` | **Inferência** | Acrescenta um terceiro script que recebe uma flor nova e diz a qual cluster pertence |
| `aula7praticadeclusters` | **Exercício prático** com Boston Housing | Dataset 100% numérico, tratamento de `NA`, mesmo pipeline aplicado em outro problema |

A linha condutora do semestre é uma única ideia:
> **Dados crus → pré-processamento → modelo não supervisionado → descrição → inferência em produção.**

---

## Aula 01 & 02 — Pré-processamento (a base de tudo)

**Pasta:** `aula 01&02`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `Pre_Processamento_Machine_Learning.pptx` | Slides teóricos (não foram lidos por ser binário, mas o conteúdo está resumido em [RESUMO_ESTUDOS.md](aula 01&02/RESUMO_ESTUDOS.md)) |
| `RESUMO_ESTUDOS.md` | Resumo escrito da teoria + comentário do código |
| `normalizacao.py` | Treina e salva um `MinMaxScaler` |
| `normalizar_nova_instancia.py` | Carrega o scaler salvo e normaliza um novo ponto |
| `dados_normalizar.csv` | 200 linhas com `idade;altura;Peso;sexo` (separador `;`, decimal `,`) |

### Conceitos chave
- **"Garbage In, Garbage Out"**: o modelo só pode ser tão bom quanto os dados ([RESUMO_ESTUDOS.md:5](aula 01&02/RESUMO_ESTUDOS.md#L5)).
- **Tipos de dados** (escalar discreto/contínuo, categórico nominal/ordinal): tabela em [RESUMO_ESTUDOS.md:17-31](aula 01&02/RESUMO_ESTUDOS.md#L17-L31). Cuidado clássico: CEP **parece** número mas é categórico ([RESUMO_ESTUDOS.md:31](aula 01&02/RESUMO_ESTUDOS.md#L31)).
- **MinMax Scaler — fórmula**: `X_norm = (X - X_min) / (X_max - X_min)` ([RESUMO_ESTUDOS.md:42](aula 01&02/RESUMO_ESTUDOS.md#L42)).
- **Sensibilidade a outliers** e **data leakage**: explicação em [RESUMO_ESTUDOS.md:50-51](aula 01&02/RESUMO_ESTUDOS.md#L50-L51).
- **Label Encoding × One-Hot Encoding**: tabela comparativa em [RESUMO_ESTUDOS.md:60-62](aula 01&02/RESUMO_ESTUDOS.md#L60-L62).

### Código essencial
- Treinar e salvar o normalizador: [normalizacao.py:11-17](aula 01&02/normalizacao.py#L11-L17).
- **Pegadinha** `fit_transform` depois de `fit` (re-treina!): [normalizacao.py:20](aula 01&02/normalizacao.py#L20) e o aviso no resumo ([RESUMO_ESTUDOS.md:99-101](aula 01&02/RESUMO_ESTUDOS.md#L99-L101)).
- Carregar o scaler salvo e normalizar **uma nova instância** com `transform` (não `fit_transform`!): [normalizar_nova_instancia.py:5-8](aula 01&02/normalizar_nova_instancia.py#L5-L8).
- Reverter para a escala original com `inverse_transform`: [normalizar_nova_instancia.py:12](aula 01&02/normalizar_nova_instancia.py#L12).

### Como ler o CSV (cuidado com `;` e `,` decimal)
```python
df = pd.read_csv('dados_normalizar.csv', sep=';', decimal=',')
```
Referência: [RESUMO_ESTUDOS.md:163-164](aula 01&02/RESUMO_ESTUDOS.md#L163-L164).

---

## Aula 03 — Pré-processamento "do zero" com pandas puro

**Pasta:** `aula03`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `aula3primeiro.txt` | Enunciado do exercício 1: implementar uma classe que normalize/desnormalize com MinMax, Label e One-Hot |
| `aula3segundo.txt` | Enunciado do exercício 2: alinhar uma **nova instância** à estrutura do treino |
| `dados_normalizar (1).csv` | Mesma base da aula anterior (`idade;altura;Peso;sexo`) |
| `exercicio2_pandas.py` | Resolução comentada dos dois exercícios + 14 "pegadinhas de prova" |

### Diferença em relação à aula 01&02
- A aula 1&2 usou **scikit-learn** (`MinMaxScaler`).
- A aula 03 obriga a entender o que está por baixo: a normalização é feita "na mão" com pandas. Você precisa **guardar e reverter** os parâmetros (min, max, mapa de categorias).

### Trechos referência
- Ler CSV com `sep=';'` e `decimal=','`: [exercicio2_pandas.py:45](aula03/exercicio2_pandas.py#L45).
- **MinMax na mão** + reversão: [exercicio2_pandas.py:67-93](aula03/exercicio2_pandas.py#L67-L93).
- **Label Encoding** com `pd.factorize` (cuidado: ordem é a de aparição, não alfabética): [exercicio2_pandas.py:106-121](aula03/exercicio2_pandas.py#L106-L121).
- **One-Hot Encoding** com `pd.get_dummies` e reversão com `pd.from_dummies`: [exercicio2_pandas.py:138-161](aula03/exercicio2_pandas.py#L138-L161).
- **Exercício 2 — pulo do gato (`reindex`)**: [exercicio2_pandas.py:178-211](aula03/exercicio2_pandas.py#L178-L211). É o que faz a nova instância caber na estrutura `[cor_azul, cor_verde, cor_vermelho]` mesmo que ela só traga `cor='azul'`.
- **Pegadinhas P1–P14** (cada uma é uma pergunta de prova com a resposta em código): [exercicio2_pandas.py:216-389](aula03/exercicio2_pandas.py#L216-L389).

### Pegadinhas que vale memorizar
| ID | Pergunta | Linha |
|---|---|---|
| P1 | Escalar para `[-1, 1]` | [228-232](aula03/exercicio2_pandas.py#L228-L232) |
| P2 | Forçar ordem do Label (`F=1, M=0`) | [242-249](aula03/exercicio2_pandas.py#L242-L249) |
| P3 | `drop_first=True` evita multicolinearidade | [258](aula03/exercicio2_pandas.py#L258) |
| P5 | Categoria desconhecida na inferência | [280-286](aula03/exercicio2_pandas.py#L280-L286) |
| P9 | Não recalcular min/max no teste (data leakage) | [327-331](aula03/exercicio2_pandas.py#L327-L331) |
| P13 | CSV com `2,05` em vez de `2.05` | [371-376](aula03/exercicio2_pandas.py#L371-L376) |

---

## Aula 04 — Primeiro contato com K-Means (clusterização)

**Pasta:** `aula4Clustes`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `iris.csv` | Base Iris (150 flores, 4 atributos numéricos + classe) — separador `;` |
| `cluster_iris.py` | Pipeline de clustering **incompleto**: para na coleta da distorção (foi onde a aula parou) |
| `dicionario_funcoes.md` | Dicionário de cada função/biblioteca usada |
| `possiveis_perguntas.md` | 39 questões de prova com resposta |

### O que é novo aqui
- **Aprendizado não supervisionado**: o algoritmo agrupa por similaridade, sem rótulos ([cluster_iris.py:5-11](aula4Clustes/cluster_iris.py#L5-L11)).
- **KMeans** + **Elbow Method** (método do cotovelo): treinar vários `k` e medir a distorção.
- `scipy.spatial.distance.cdist` para calcular distâncias entre pontos e centróides.

### Trechos referência
- Pipeline de pré-processamento (mesmo da aula 1&2): [cluster_iris.py:23-79](aula4Clustes/cluster_iris.py#L23-L79).
- **Loop do cotovelo** (que ficou incompleto — só treina, não calcula a distorção): [cluster_iris.py:91-109](aula4Clustes/cluster_iris.py#L91-L109).
- O comentário do professor avisando onde a aula parou: [cluster_iris.py:111-112](aula4Clustes/cluster_iris.py#L111-L112).

### Atributos importantes do KMeans (depois do `.fit()`)
| Atributo | Significado | Referência |
|---|---|---|
| `cluster_centers_` | Coordenadas dos centróides | [dicionario_funcoes.md:97](aula4Clustes/dicionario_funcoes.md#L97) |
| `labels_` | Cluster de cada ponto | [dicionario_funcoes.md:98](aula4Clustes/dicionario_funcoes.md#L98) |
| `inertia_` | Distorção (soma dos quadrados das distâncias) | [dicionario_funcoes.md:99](aula4Clustes/dicionario_funcoes.md#L99) |

### Por que `range(1, dados.shape[0])` é uma má ideia?
Treinaria 149 modelos. Na prática usa-se `range(1, 11)`. Resposta completa em [possiveis_perguntas.md:199-200](aula4Clustes/possiveis_perguntas.md#L199-L200).

---

## Aula 05 — Cotovelo automático + descritor

**Pasta:** `aula5clusters`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `iris.csv` | Mesma base da aula 04 |
| `cluster_iris (1).py` | Pipeline **completo**: agora calcula a distorção, escolhe o `k` ótimo e salva o modelo |
| `descritor_cluster.py` | **Novo** — carrega o modelo salvo e descreve cada cluster |
| `requirements.txt` | `scikit-learn`, `pandas`, `matplotlib` |
| `GUIA_ESTUDO.md` | Dicionário + 14 perguntas de prova |

### Diferença em relação à aula 04
1. **Calcula a distorção** (que ficou faltando na aula 04): [cluster_iris (1).py:106-113](aula5clusters/cluster_iris (1).py#L106-L113).
2. **Cotovelo matemático** (sem precisar olhar gráfico): traça uma reta entre o primeiro e o último ponto da curva e escolhe o ponto mais distante dessa reta — fórmula da distância ponto-reta da geometria analítica. Veja [cluster_iris (1).py:124-158](aula5clusters/cluster_iris (1).py#L124-L158).
3. **Salva o modelo** com pickle: [cluster_iris (1).py:169](aula5clusters/cluster_iris (1).py#L169).
4. **Descritor** — interpreta os clusters em valores reais (cm) desnormalizando os centróides: [descritor_cluster.py](aula5clusters/descritor_cluster.py).
   - Carrega o modelo e o normalizador: [descritor_cluster.py:19-24](aula5clusters/descritor_cluster.py#L19-L24).
   - Desnormaliza os atributos numéricos: [descritor_cluster.py:53-65](aula5clusters/descritor_cluster.py#L53-L65).
   - Reverte o One-Hot com `pd.from_dummies` (precisa **arredondar** primeiro!): [descritor_cluster.py:80-85](aula5clusters/descritor_cluster.py#L80-L85).

### Fórmula do cotovelo matemático
Distância de um ponto `(x, y)` a uma reta passando por `(x0, y0)` e `(xn, yn)`:
```
d = |(yn-y0)·x − (xn-x0)·y + xn·y0 − yn·x0| / √((yn-y0)² + (xn-x0)²)
```
O `k` ótimo é o ponto com a **maior** `d`. Implementação em [cluster_iris (1).py:137-158](aula5clusters/cluster_iris (1).py#L137-L158).

### Pipeline visual
Veja o diagrama em [GUIA_ESTUDO.md:10-33](aula5clusters/GUIA_ESTUDO.md#L10-L33).

---

## Aula 06 — Inferência (predizer cluster de uma nova flor)

**Pasta:** `aula6clusters`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `cluster_iris (2).py` | **Idêntico** ao da aula 05 (treina e salva) |
| `descritor_cluster (1).py` | **Quase idêntico** ao da aula 05, mas agora **junta numérico + class** no print: [descritor_cluster (1).py:62-64](aula6clusters/descritor_cluster (1).py#L62-L64) |
| `iris_inferencia.py` | **Novo** — recebe uma flor desconhecida e prediz o cluster |
| `requirements (1).txt` | Mesmas dependências |
| `GUIA_ESTUDO.md` | Dicionário + 15 perguntas |

### Diferença em relação à aula 05
- **Inferência** entra como terceiro script. Cobre o caso de "modelo em produção": entra um dado novo, sai a predição.
- **Truque importante** da inferência: a entrada precisa ter as mesmas 7 colunas usadas no treino (4 numéricas + 3 one-hot). Quando o usuário só sabe as 4 medidas, o código:
  1. Cria um DataFrame "molde" com as 7 colunas: [iris_inferencia.py:17](aula6clusters/iris_inferencia.py#L17).
  2. Normaliza só as 4 medidas (com `transform`, **não** `fit_transform`!): [iris_inferencia.py:32](aula6clusters/iris_inferencia.py#L32).
  3. Concatena com o molde e preenche as colunas one-hot ausentes com 0 via `.fillna(0)`: [iris_inferencia.py:44](aula6clusters/iris_inferencia.py#L44).
  4. Chama `cluster_iris.predict(...)`: [iris_inferencia.py:47](aula6clusters/iris_inferencia.py#L47).

### Por que `transform` e não `fit_transform` na inferência?
Porque `fit_transform` reaprenderia o min/max **só com a amostra nova** (1 ponto → min=max → divisão por zero / normalização errada). Resposta completa em [GUIA_ESTUDO.md:127-128](aula6clusters/GUIA_ESTUDO.md#L127-L128).

---

## Aula 07 — Prática: aplicar o pipeline ao Boston Housing

**Pasta:** `aula7praticadeclusters`

### O que tem na pasta
| Arquivo | Função |
|---|---|
| `exercicio.txt` | Enunciado: clusterizar imóveis do Boston Housing |
| `HousingData.csv` | Boston Housing — 506 imóveis, 14 colunas numéricas, **separador `,`** (e tem `NA` no meio!) |
| `cluster_housing.py` | Treina e salva o modelo |
| `descritor_cluster_housing.py` | Descreve os clusters como "perfis de imóvel" |
| `housing_inferencia.py` | Classifica um imóvel novo |
| `requirements.txt` | `pandas`, `scikit-learn`, `scipy`, `numpy`, `matplotlib` |
| `GUIA_ESTUDO.md` | Dicionário das 14 colunas + 20 perguntas |

### Diferenças em relação à Iris (aulas 4–6)
| Aspecto | Iris | Boston |
|---|---|---|
| Separador do CSV | `;` | `,` |
| Tem `NA`? | Não | **Sim** — tratado com `fillna(median)` em [cluster_housing.py:27](aula7praticadeclusters/cluster_housing.py#L27) |
| Tem categórica não-numérica? | Sim (`class`) — usa One-Hot | Não — todas as 14 são numéricas; `CHAS` já vem como 0/1 |
| Faixa de `K` testada | `range(1, dados.shape[0])` (caro) | `range(1, 21)` (sensato) — [cluster_housing.py:85](aula7praticadeclusters/cluster_housing.py#L85) |
| O que cada cluster significa | Espécie de flor | Perfil de bairro (caro/limpo, carente/poluído, etc.) |

### Trechos chave
- **Imputação da mediana** para tratar `NA`: [cluster_housing.py:27](aula7praticadeclusters/cluster_housing.py#L27).
- **Faixa enxuta de `K`** (`range(1, 21)`): [cluster_housing.py:85](aula7praticadeclusters/cluster_housing.py#L85).
- **Cotovelo matemático** (mesmo código da Iris, só muda o nome dos arquivos): [cluster_housing.py:125-145](aula7praticadeclusters/cluster_housing.py#L125-L145).
- **Tamanho de cada cluster** (quantos imóveis caíram em cada grupo): [descritor_cluster_housing.py:82-86](aula7praticadeclusters/descritor_cluster_housing.py#L82-L86).
- **Inferência com 14 atributos**: [housing_inferencia.py:28-43](aula7praticadeclusters/housing_inferencia.py#L28-L43).

### Significado das 14 colunas (resumo)
| Coluna | Significa |
|---|---|
| CRIM | Criminalidade per capita |
| ZN | Lotes residenciais grandes |
| INDUS | Hectares comerciais não-varejo |
| CHAS | Faz divisa com Rio Charles? (0/1) |
| NOX | Poluição (óxido nítrico) |
| RM | Média de quartos por imóvel |
| AGE | % de imóveis pré-1940 |
| DIS | Distância a centros de emprego |
| RAD | Acessibilidade a rodovias |
| TAX | Imposto territorial |
| PTRATIO | Razão aluno-professor |
| B | Proxy demográfica |
| LSTAT | % população baixa renda |
| MEDV | Valor mediano dos imóveis |

Tabela completa em [GUIA_ESTUDO.md:13-29](aula7praticadeclusters/GUIA_ESTUDO.md#L13-L29).

---

## Conceitos transversais (caem em qualquer prova)

### 1. `fit` × `transform` × `fit_transform`
- `fit` → APRENDE parâmetros (min/max, centróides, …).
- `transform` → APLICA o aprendido em novos dados.
- `fit_transform` → faz os dois (use **apenas no treino**).

**Regra de ouro:** dados de teste / inferência → **só `transform`**. Senão = data leakage.
Referência: [aula5clusters/GUIA_ESTUDO.md:232-237](aula5clusters/GUIA_ESTUDO.md#L232-L237).

### 2. Por que normalizar antes de clusterizar?
Porque o KMeans usa **distância euclidiana** e atributos com escalas maiores dominam o cálculo. Normalizar coloca todos em `[0, 1]` e dá peso igual.
Exemplo no Boston: TAX vai a ~711, NOX a ~0.87 — sem normalizar, TAX engole tudo. ([aula7praticadeclusters/GUIA_ESTUDO.md:230](aula7praticadeclusters/GUIA_ESTUDO.md#L230))

### 3. Por que `random_state=42`?
KMeans inicializa centróides aleatoriamente. Fixar a semente garante **reprodutibilidade** (mesmo resultado a cada execução). O número 42 é apenas convenção.

### 4. Por que `pickle`?
Para usar **exatamente** o mesmo normalizador / modelo na inferência. Se criasse um novo `MinMaxScaler` no descritor, ele teria min/max diferentes e o `inverse_transform` daria valores errados. ([aula5clusters/GUIA_ESTUDO.md:208-210](aula5clusters/GUIA_ESTUDO.md#L208-L210))

### 5. O que é a "distorção"?
Média das distâncias mínimas entre cada ponto e seu centróide (também conhecida como WCSS / inércia). Quanto MENOR, mais compactos os clusters — mas com `k=N` ela vira zero, daí precisa do cotovelo. ([aula4Clustes/possiveis_perguntas.md:194](aula4Clustes/possiveis_perguntas.md#L194))

### 6. Método do cotovelo (Elbow Method)
Plota distorção × k. O ponto onde a curva "dobra" é o k ótimo. No código deste curso, em vez de olhar o gráfico, usa-se a **distância ponto-reta** entre primeiro e último ponto da curva — o `k` que mais se afasta dessa reta é o cotovelo. ([aula5clusters/cluster_iris (1).py:124-158](aula5clusters/cluster_iris (1).py#L124-L158))

### 7. Pipeline padrão de qualquer projeto de clustering deste curso
```
CSV bruto
  ↓ pd.read_csv (cuidado: sep e decimal)
  ↓ tratar NA (fillna)            ← só faz no Boston
  ↓ separar numéricas × categóricas
  ↓ MinMaxScaler nas numéricas
  ↓ pd.get_dummies nas categóricas (One-Hot)
  ↓ join → DataFrame único
  ↓ Elbow → escolher k ótimo
  ↓ KMeans(k).fit(...)
  ↓ pickle.dump (modelo + normalizador)

Em outro script:
  pickle.load → cluster_centers_ → inverse_transform → DESCRIÇÃO DOS CLUSTERS

Em produção:
  novo dado → transform (não fit!) → predict → CLUSTER DA INSTÂNCIA
```

---

## Glossário relâmpago

| Termo | Significado curto |
|---|---|
| **Aprendizado não supervisionado** | Treina sem rótulos — o algoritmo descobre os grupos |
| **Cluster** | Grupo de pontos parecidos |
| **Centróide** | Centro geométrico de um cluster |
| **Distorção / Inércia / WCSS** | Soma/média das distâncias dos pontos ao centróide do seu cluster |
| **Hiperparâmetro** | Parâmetro que você escolhe **antes** do treino (ex.: k, eps, min_samples) |
| **Normalização (Min-Max)** | Reescala para `[0, 1]` |
| **Padronização (Z-score)** | Reescala para média 0, desvio 1 |
| **One-Hot Encoding** | Categoria → várias colunas 0/1 |
| **Label Encoding** | Categoria → um inteiro por categoria |
| **Pickle** | Formato binário do Python para salvar objetos |
| **Data leakage** | Informação do teste "vaza" para o treino — clássico ao chamar `fit` no teste |
| **Cotovelo (Elbow)** | Método para escolher k ótimo no KMeans |

---

## Como estudar para a prova com este material

1. **Leia este arquivo** uma vez de ponta a ponta para o panorama.
2. **Abra cada aula em ordem** (01 → 07) e siga as referências `arquivo:linha`. Tente ler o código sem olhar o comentário e depois confira.
3. **Faça os exercícios** das pastas `aula03` e `aula7praticadeclusters` adaptando os scripts de Iris.
4. **Estude o arquivo [POSSIVEIS_PERGUNTAS.md](POSSIVEIS_PERGUNTAS.md)** — ele consolida as perguntas das 7 aulas.
5. **Decorar é menos importante** do que entender o **porquê**: por que normalizar, por que `transform` e não `fit_transform`, por que salvar com pickle, por que o cotovelo, etc.
