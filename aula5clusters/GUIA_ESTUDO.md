# Guia de Estudo — Clusterização da base Iris (K-Means)

Este guia complementa os arquivos `cluster_iris (1).py` (treina e salva o modelo)
e `descritor_cluster.py` (carrega o modelo e descreve cada cluster).

---

## 1. Visão geral do pipeline

```
iris.csv
   │
   ▼
[ cluster_iris (1).py ]
   1. Lê o CSV
   2. Separa colunas numéricas x categóricas (class)
   3. Normaliza numéricas (MinMaxScaler) -> 0..1
   4. Codifica a class (One-Hot Encoding) -> 3 colunas binárias
   5. Junta tudo num DataFrame
   6. Testa K = 1..N e mede a "distorção" (Elbow Method)
   7. Acha o K ótimo geometricamente (maior distância à reta)
   8. Treina o KMeans final com o K ótimo
   9. Salva: normalizador_iris.pkl  +  cluster_iris.pkl
   │
   ▼
[ descritor_cluster.py ]
   1. Carrega os dois .pkl
   2. Pega cluster_model.cluster_centers_ (centroides normalizados)
   3. Desnormaliza os atributos numéricos (inverse_transform)
   4. Reverte o One-Hot (pd.from_dummies) para descobrir a classe
      predominante em cada centroide
   5. Imprime a classe de cada cluster
```

---

## 2. Dicionário das funções e parâmetros usados

### pandas (`pd`)

| Função / método | O que faz |
|---|---|
| `pd.read_csv('iris.csv', sep=';')` | Lê um arquivo CSV. `sep=';'` define o separador de colunas. |
| `dados.drop(columns=['class'])` | Remove uma coluna do DataFrame (sem alterar o original). |
| `dados['class']` | Acessa uma coluna específica como Series. |
| `pd.get_dummies(serie, prefix_sep='_', dtype=int)` | One-Hot Encoding: transforma uma coluna categórica em N colunas binárias (0/1). |
| `pd.DataFrame(matriz, columns=...)` | Constrói um DataFrame a partir de uma matriz numpy, atribuindo nomes às colunas. |
| `df1.join(df2)` | Junta dois DataFrames lado a lado (pelo índice). |
| `df.shape[0]` | Número de linhas do DataFrame. |
| `df.columns` | Lista os nomes das colunas. |
| `pd.from_dummies(df, sep='_')` | Operação INVERSA do `get_dummies`: recria uma coluna categórica a partir das colunas binárias. |
| `df.round(0).astype(int)` | Arredonda valores e converte para inteiro (necessário antes do `from_dummies`). |

### scikit-learn (`sklearn`)

| Função / método | O que faz |
|---|---|
| `MinMaxScaler()` | Cria o normalizador que escala valores para o intervalo [0, 1]. Fórmula: `(x - min) / (max - min)`. |
| `scaler.fit(dados_num)` | Calcula min e max de cada coluna (NÃO transforma ainda). |
| `scaler.fit_transform(dados_num)` | Faz fit + transform de uma vez. Retorna matriz numpy normalizada. |
| `normalizador.inverse_transform(matriz)` | DESFAZ a normalização, voltando aos valores originais. |
| `KMeans(n_clusters=i, random_state=42)` | Cria o modelo de clusterização. `n_clusters` = quantos grupos formar. `random_state` fixa a aleatoriedade para reprodutibilidade. |
| `.fit(dados_norm)` | Treina o KMeans (encontra os centroides). |
| `cluster_model.cluster_centers_` | Atributo: matriz com as coordenadas dos centroides (1 linha por cluster). |
| `cluster_model.labels_` | (não usado aqui, mas importante) Vetor com o cluster atribuído a cada ponto. |

### scipy

| Função | O que faz |
|---|---|
| `cdist(A, B, 'euclidean')` | Calcula a distância (euclidiana) de cada linha de A até cada linha de B. Retorna matriz `len(A) x len(B)`. |

### numpy (`np`)

| Função | O que faz |
|---|---|
| `np.min(matriz, axis=1)` | Para cada LINHA, retorna o menor valor (axis=1 = ao longo das colunas). |
| `np.max(lista)` | Maior valor da lista. |

### math

| Função | O que faz |
|---|---|
| `math.sqrt(x)` | Raiz quadrada. Aqui é usada na fórmula da distância de um ponto a uma reta. |

### pickle

| Função | O que faz |
|---|---|
| `pickle.dump(obj, open('arq.pkl', 'wb'))` | Serializa (salva) um objeto Python em arquivo binário. `'wb'` = write binary. |
| `pickle.load(open('arq.pkl', 'rb'))` | Lê o arquivo binário e reconstrói o objeto. `'rb'` = read binary. |

### matplotlib (`plt`) — está importado mas o bloco está comentado

| Função | O que faz |
|---|---|
| `plt.subplots()` | Cria figura e eixo. |
| `ax.plot(x, y)` | Desenha a linha do gráfico. |
| `ax.set(xlabel=..., ylabel=...)` | Define rótulos dos eixos. |
| `plt.show()` | Exibe o gráfico. |

---

## 3. Conceitos-chave (podem cair na prova)

### 3.1 Aprendizado não supervisionado
- Não há "resposta certa" no treino. O algoritmo agrupa pela **similaridade**.
- A coluna `class` foi incluída no treino só como mais um atributo (via one-hot),
  não como rótulo. Por isso o KMeans tende a separar bem as 3 espécies.

### 3.2 Por que normalizar?
- O KMeans usa **distância euclidiana**. Atributos com escalas maiores dominam o
  cálculo. Normalizar coloca tudo em [0, 1] e dá peso parecido a cada atributo.

### 3.3 One-Hot Encoding
- Converte texto em números sem inventar uma ordem falsa.
- `Iris-setosa` vira a tripla `(1, 0, 0)`, `versicolor` vira `(0, 1, 0)`, etc.

### 3.4 Método do cotovelo (Elbow Method)
- Treina vários KMeans com K diferentes e mede a **distorção** (média das menores
  distâncias dos pontos aos centroides).
- A curva cai rápido no começo e depois "achata". O ponto onde ela "dobra" é o
  cotovelo — bom equilíbrio entre poucos grupos e baixa distorção.

### 3.5 Como o código acha o cotovelo automaticamente
- Traça uma reta entre o primeiro e o último ponto da curva.
- Para cada ponto, calcula a distância perpendicular até essa reta.
- O ponto MAIS LONGE da reta é o cotovelo → K ótimo.

### 3.6 Centroide
- "Centro de massa" de cada cluster, com uma coordenada para cada atributo.
- No descritor, desnormalizamos esses centroides para interpretar em cm e
  descobrir qual classe domina cada grupo.

---

## 4. Perguntas que podem cair na prova

### 4.1 "Como mudar o número de clusters manualmente para 5, ignorando o cálculo automático?"
Antes da última instanciação do KMeans, em vez de:
```python
cluster_model = KMeans(n_clusters=numero_clusters_otimo, random_state=42).fit(dados_norm)
```
basta forçar:
```python
cluster_model = KMeans(n_clusters=5, random_state=42).fit(dados_norm)
```

### 4.2 "Como trocar a normalização MinMax por padronização Z-score (StandardScaler)?"
Trocar o import e a instância:
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
```
O resto do pipeline continua igual (`fit`, `fit_transform`, `inverse_transform`
funcionam do mesmo jeito).

### 4.3 "Como mostrar o gráfico do cotovelo (Elbow)?"
Está comentado no código. Basta descomentar:
```python
fig, ax = plt.subplots()
ax.plot(K, distortions)
ax.set(xlabel='n Clusters', ylabel='Distorcoes')
ax.grid()
plt.show()
```

### 4.4 "Como mudar a métrica de distância de euclidiana para Manhattan?"
No `cdist`:
```python
cdist(dados_norm, cluster_model.cluster_centers_, 'cityblock')
```
(`'cityblock'` é o nome do scipy para Manhattan).
**Atenção:** o KMeans do sklearn em si usa euclidiana internamente — a troca
no `cdist` afeta só o cálculo da distorção. Para o KMeans aceitar outra métrica
seria preciso usar `KMedoids` (do `sklearn_extra.cluster`).

### 4.5 "Como mudar a posição/ordem das colunas ao apresentar a estrutura no descritor?"
No `descritor_cluster.py`, alterar a ordem da lista `columns_names`:
```python
columns_names = ['petal_length', 'petal_width',
                 'sepal_length', 'sepal_width',
                 'Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
```
**ATENÇÃO IMPORTANTE:** essa lista precisa bater com a ordem em que as colunas
foram passadas para o KMeans no treino (`dados_norm`). Mudar só aqui sem mudar
no treino vai trocar os rótulos errados nos centroides.
A forma segura é também reordenar o DataFrame `dataframe` depois de criado:
```python
dataframe = dataframe[['petal_length', 'petal_width',
                       'sepal_length', 'sepal_width',
                       'Iris-setosa', 'Iris-versicolor', 'Iris-virginica']]
```

### 4.6 "Como mostrar também os atributos numéricos desnormalizados (não só a class)?"
No final do `descritor_cluster.py`, em vez de só `print(class_dataframe)`:
```python
resultado = atributos_num_desnorm.join(class_dataframe)
print(resultado)
```

### 4.7 "Por que o `random_state=42`?"
O KMeans inicializa centroides aleatoriamente. `random_state` fixa a semente,
garantindo que toda execução produza o mesmo resultado (reprodutibilidade).
Mudando o número, o resultado pode variar levemente.

### 4.8 "Por que salvar o normalizador com pickle?"
Para usar EXATAMENTE o mesmo min/max no descritor (e em qualquer dado novo).
Se criássemos um novo `MinMaxScaler` no descritor, ele teria min/max diferentes
e o `inverse_transform` daria valores errados.

### 4.9 "O que é a 'distorção' calculada no for?"
É a média da distância de cada ponto até o centroide mais próximo dele.
Quanto MENOR, mais compactos (homogêneos) estão os clusters.
A distorção sempre cai conforme K aumenta — por isso usamos o cotovelo
em vez de "minimizar".

### 4.10 "Posso usar a class no treino do KMeans? Não é cheating?"
No código, a `class` foi codificada em one-hot e incluída no `dados_norm`.
Isso ajuda o KMeans a separar as espécies (vira um sinal forte). Em um cenário
realmente não supervisionado **não teríamos** a class disponível e o treino
seria só com os 4 atributos numéricos. É uma escolha didática deste exemplo.

### 4.11 "Como prever o cluster de uma flor nova?"
```python
nova = [[5.1, 3.5, 1.4, 0.2]]      # 4 atributos numéricos
nova_norm = normalizador.transform(nova)
# precisaria também acrescentar as 3 colunas one-hot zeradas se mantiver o pipeline
cluster_model.predict(nova_norm)   # devolve o número do cluster
```

### 4.12 "Diferença entre fit, transform e fit_transform?"
- `fit` → só APRENDE os parâmetros (min/max no scaler; centroides no KMeans).
- `transform` → APLICA o que foi aprendido nos dados.
- `fit_transform` → faz os dois de uma vez. Útil no treino, **não** em dados novos
  (em dados novos use só `transform`, senão você reaprende os parâmetros).

### 4.13 "O que é o cluster_centers_ ?"
Atributo do KMeans que armazena as coordenadas (no espaço normalizado) de cada
centroide. Cada linha = um cluster, cada coluna = um atributo.

### 4.14 "Por que `range(1, dados.shape[0])` e não um valor menor?"
O código testa K de 1 até nº de linhas - 1. É excessivo (geralmente basta K até
~10 ou 15), mas funciona. Para reduzir tempo, troque por `range(1, 11)`.

---

## 5. Glossário rápido

- **Cluster**: grupo de pontos parecidos.
- **Centroide**: ponto médio (centro) de um cluster.
- **Distorção / Inércia**: soma/média das distâncias dos pontos aos seus centroides.
- **Hiperparâmetro**: parâmetro que você escolhe ANTES do treino (ex.: K).
- **Normalização**: ajustar a escala dos dados (MinMax, Z-score, etc.).
- **One-Hot Encoding**: virar categoria em colunas 0/1.
- **Pickle**: formato binário do Python para salvar objetos.
