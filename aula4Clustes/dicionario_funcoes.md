# Dicionário de Funções e Bibliotecas — `cluster_iris.py`

Referência rápida de cada função/método usado no código, na ordem em que aparece.

---

## 1. `pandas` (importado como `pd`)

### `pd.read_csv(filepath, sep=';')`
- **O que faz:** lê um arquivo CSV e devolve um `DataFrame` (tabela).
- **Parâmetros importantes:**
  - `filepath`: caminho do arquivo.
  - `sep`: separador de colunas (`,` por padrão; aqui é `;`).
  - `header`: linha do cabeçalho (padrão = 0, primeira linha).
  - `encoding`: codificação do arquivo (`'utf-8'`, `'latin-1'`, etc.).

### `DataFrame.drop(columns=['nome'])`
- **O que faz:** retorna uma cópia do DataFrame **sem** as colunas indicadas.
- **Importante:** não altera o original (a menos que use `inplace=True`).

### `DataFrame['coluna']`
- **O que faz:** seleciona uma coluna (devolve uma `Series`).
- Para várias colunas, use lista dupla: `dados[['col1', 'col2']]`.

### `pd.get_dummies(serie, prefix_sep='_', dtype=int)`
- **O que faz:** aplica **One-Hot Encoding** — transforma cada categoria em uma coluna binária 0/1.
- **Parâmetros:**
  - `prefix_sep`: separador entre o nome original e o valor (ex.: `class_Iris-setosa`).
  - `dtype`: tipo das colunas geradas (`int`, `bool`, `float`).
  - `drop_first=True`: descarta a primeira categoria (evita multicolinearidade).

### `pd.DataFrame(dados, columns=...)`
- **O que faz:** cria um DataFrame a partir de uma matriz/array, opcionalmente nomeando as colunas.

### `DataFrame.join(outroDataFrame)`
- **O que faz:** concatena dois DataFrames **lado a lado** (alinhando pelo índice das linhas).
- Diferença para `concat`: `join` alinha por índice; `concat` empilha (axis=0) ou junta colunas (axis=1).

### `DataFrame.shape`
- **O que faz:** devolve uma tupla `(nº_linhas, nº_colunas)`.
- `dados.shape[0]` → nº de linhas; `dados.shape[1]` → nº de colunas.

---

## 2. `sklearn.preprocessing.MinMaxScaler`

### `MinMaxScaler(feature_range=(0, 1))`
- **O que faz:** instancia um normalizador que reescala cada coluna para o intervalo definido (padrão `[0, 1]`).
- **Fórmula:** `x_norm = (x - min) / (max - min)`.

### `scaler.fit(X)`
- **O que faz:** **aprende** os parâmetros (mínimo e máximo de cada coluna), mas **não transforma** os dados.
- Devolve o próprio scaler treinado.

### `scaler.transform(X)`
- **O que faz:** **aplica** a normalização usando os parâmetros aprendidos no `fit`.
- Devolve uma **matriz numpy** (sem nomes de colunas).

### `scaler.fit_transform(X)`
- **O que faz:** atalho para `fit(X)` seguido de `transform(X)`.
- ⚠️ **Cuidado:** se você chamar `fit_transform` depois de já ter chamado `fit`, ele **re-treina** o scaler e descarta o aprendizado anterior.

### `scaler.inverse_transform(X_norm)`
- **O que faz:** desfaz a normalização (volta aos valores originais).

---

## 3. `pickle`

### `pickle.dump(objeto, arquivo)`
- **O que faz:** serializa um objeto Python e grava em um arquivo binário.
- Uso: `pickle.dump(modelo, open('arquivo.pkl', 'wb'))`.
- `'wb'` = write binary.

### `pickle.load(arquivo)`
- **O que faz:** lê um objeto serializado de volta.
- Uso: `modelo = pickle.load(open('arquivo.pkl', 'rb'))`.
- `'rb'` = read binary.

---

## 4. `sklearn.cluster.KMeans`

### `KMeans(n_clusters=k, random_state=42)`
- **O que faz:** instancia o algoritmo K-Means.
- **Parâmetros principais:**
  - `n_clusters`: número de grupos (k).
  - `random_state`: semente aleatória (garante reprodutibilidade).
  - `init`: estratégia de inicialização dos centróides (`'k-means++'` por padrão, melhor que aleatório).
  - `n_init`: quantas vezes rodar com inicializações diferentes (escolhe a melhor).
  - `max_iter`: máximo de iterações por execução (padrão 300).

### `kmeans.fit(X)`
- **O que faz:** treina o modelo — encontra os centróides que minimizam a distância intra-cluster.

### Atributos importantes após `.fit()`:
- `kmeans.cluster_centers_`: coordenadas dos centróides finais.
- `kmeans.labels_`: a qual cluster cada ponto foi atribuído.
- `kmeans.inertia_`: **soma dos quadrados das distâncias** de cada ponto ao seu centróide (a "distorção" — quanto menor, mais compactos os clusters).
- `kmeans.n_iter_`: nº de iterações até a convergência.

### `kmeans.predict(X_novo)`
- **O que faz:** atribui novos pontos a um dos clusters já formados.

---

## 5. `scipy.spatial.distance.cdist`

### `cdist(XA, XB, metric='euclidean')`
- **O que faz:** calcula a distância entre **cada par** de pontos de dois conjuntos.
- Devolve uma matriz `len(XA) x len(XB)`.
- **Métricas comuns:** `'euclidean'` (padrão), `'manhattan'` (cityblock), `'cosine'`, `'chebyshev'`.
- **Uso típico no método do cotovelo:**
  ```python
  cdist(dados_norm, kmeans.cluster_centers_, 'euclidean')
  ```
  → matriz onde cada linha é a distância de um ponto a cada centróide.

---

## 6. `numpy` (importado como `np`)

### Funções úteis nesse contexto:
- `np.min(matriz, axis=1)`: pega o menor valor de cada linha → distância ao centróide mais próximo.
- `np.sum(...)`: soma os valores.
- `np.mean(...)`: média (usada para calcular a distorção média).

---

## 7. `matplotlib.pyplot` (importado como `plt`)

### `plt.plot(x, y, 'bx-')`
- **O que faz:** desenha um gráfico de linha. `'bx-'` = azul, marcador X, linha sólida.

### `plt.xlabel('texto')` / `plt.ylabel('texto')`
- Definem os rótulos dos eixos.

### `plt.title('texto')`
- Define o título do gráfico.

### `plt.show()`
- Exibe o gráfico em uma janela.

---

## 8. `math`

- Importado mas não usado diretamente no trecho atual. Geralmente útil para `math.sqrt`, `math.log`, etc.

---

## 9. Funções nativas do Python

### `range(início, fim)`
- Gera uma sequência de inteiros de `início` até `fim - 1`.
- Ex.: `range(1, 10)` → 1, 2, 3, 4, 5, 6, 7, 8, 9.

### `open(caminho, modo)`
- Abre um arquivo. Modos comuns:
  - `'r'`: leitura texto.
  - `'w'`: escrita texto (sobrescreve).
  - `'rb'` / `'wb'`: leitura/escrita binária.

### `for i in iterável:`
- Loop que percorre cada elemento.
