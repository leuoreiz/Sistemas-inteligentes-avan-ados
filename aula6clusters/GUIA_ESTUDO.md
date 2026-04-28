# Guia de Estudo — Clusterização Iris (KMeans)

Documento de apoio aos três scripts da pasta:
- `cluster_iris (2).py` — treina o modelo de clusters
- `descritor_cluster (1).py` — descreve cada cluster (desnormaliza centróides)
- `iris_inferencia.py` — usa o modelo treinado para classificar uma nova flor

---

## 1. Dicionário de funções e bibliotecas usadas

### `pandas` (pd)
| Função | O que faz |
|---|---|
| `pd.read_csv(arquivo, sep=';')` | Lê um arquivo CSV. O parâmetro `sep` define o caractere separador (vírgula, ponto-e-vírgula, etc.). |
| `pd.DataFrame(dados, columns=...)` | Cria uma tabela (DataFrame) a partir de uma matriz/array, atribuindo nomes às colunas. |
| `df.drop(columns=['x'])` | Retorna o DataFrame **sem** a(s) coluna(s) listada(s). Útil para separar atributos. |
| `df['col']` | Acessa uma única coluna do DataFrame (vira uma Series). |
| `pd.get_dummies(serie, prefix_sep='_', dtype=int)` | Aplica **One-Hot Encoding**: transforma uma coluna categórica em várias colunas binárias (0/1). |
| `pd.from_dummies(df)` | Operação **inversa** do `get_dummies`: junta colunas binárias de volta em uma única coluna categórica. |
| `df1.join(df2)` | Une dois DataFrames lado a lado (pelas colunas). |
| `pd.concat([df1, df2])` | Empilha DataFrames verticalmente (ou horizontalmente com `axis=1`). |
| `df.fillna(0)` | Preenche valores ausentes (NaN) com o valor informado. |
| `df.shape` | Retorna `(linhas, colunas)`. `df.shape[0]` = nº de linhas. |
| `df.columns` | Retorna os nomes das colunas. |
| `df.round(0).astype(int)` | Arredonda valores e converte o tipo para inteiro. |

### `sklearn.preprocessing.MinMaxScaler`
| Método | O que faz |
|---|---|
| `MinMaxScaler()` | Instancia o normalizador (ainda sem dados). |
| `.fit(dados)` | Aprende o **mínimo** e o **máximo** de cada coluna. |
| `.transform(dados)` | Aplica a normalização: `(x - min) / (max - min)` → resultado entre 0 e 1. |
| `.fit_transform(dados)` | Faz `fit` e `transform` de uma vez (use só no treino, **nunca** em dados novos). |
| `.inverse_transform(dados_normalizados)` | Desfaz a normalização, retornando aos valores originais. |

### `sklearn.cluster.KMeans`
| Atributo / Método | O que faz |
|---|---|
| `KMeans(n_clusters=k, random_state=42)` | Cria o modelo com `k` clusters. `random_state` garante resultados reprodutíveis. |
| `.fit(dados)` | Treina o modelo (encontra os centróides). |
| `.predict(dados_novos)` | Retorna o nº do cluster ao qual cada nova instância pertence. |
| `.cluster_centers_` | Matriz com as coordenadas dos centróides aprendidos (linhas = clusters, colunas = atributos). |
| `.labels_` | Vetor com o cluster atribuído a cada ponto do treinamento. |
| `.inertia_` | Soma das distâncias quadradas dos pontos ao centróide mais próximo (medida interna de erro). |

### `scipy.spatial.distance.cdist`
| Função | O que faz |
|---|---|
| `cdist(A, B, 'euclidean')` | Retorna uma matriz com a distância euclidiana entre cada ponto de A e cada ponto de B. Outras métricas: `'manhattan'`, `'cosine'`, `'minkowski'`. |

### `numpy` (np)
| Função | O que faz |
|---|---|
| `np.min(matriz, axis=1)` | Retorna o menor valor de cada **linha** (axis=1) ou **coluna** (axis=0). |
| `np.max(lista)` | Maior valor da estrutura. |

### `math`
| Função | O que faz |
|---|---|
| `math.sqrt(x)` | Raiz quadrada. |

### `pickle`
| Função | O que faz |
|---|---|
| `pickle.dump(obj, open('arq.pkl','wb'))` | **Salva** um objeto Python em arquivo binário. `'wb'` = write binary. |
| `pickle.load(open('arq.pkl','rb'))` | **Carrega** o objeto salvo. `'rb'` = read binary. |

### `matplotlib.pyplot` (plt) — comentado no código
| Função | O que faz |
|---|---|
| `plt.subplots()` | Cria figura e eixos para o gráfico. |
| `ax.plot(x, y)` | Desenha linha. |
| `ax.set(xlabel=..., ylabel=...)` | Define rótulos dos eixos. |
| `ax.grid()` | Adiciona grade. |
| `plt.show()` | Exibe o gráfico. |

---

## 2. Conceitos importantes

- **Aprendizado não supervisionado**: o modelo agrupa dados **sem rótulos**. KMeans é o exemplo clássico.
- **Centróide**: ponto médio que representa o "centro" de um cluster.
- **Distorção** (usada aqui): média das distâncias mínimas entre cada ponto e seu centróide. Quanto **menor**, melhor o agrupamento — mas com K=N (um cluster por ponto) ela seria zero, então existe um equilíbrio.
- **Método do Cotovelo (Elbow)**: técnica para encontrar o K ótimo. Plota-se distorção × K e procura-se o "joelho" da curva, onde aumentar K já não reduz muito a distorção.
- **Cotovelo matemático (no código)**: traça-se uma reta entre o primeiro e o último ponto da curva e escolhe-se o ponto **mais distante** dessa reta — automatiza a escolha sem precisar olhar o gráfico.
- **One-Hot Encoding**: converter categorias em colunas binárias. Necessário porque KMeans trabalha com distâncias numéricas.
- **Normalização Min-Max**: coloca todos os atributos numéricos na mesma escala [0,1]. Importante porque KMeans é sensível à escala (pétala em cm vs sépala em cm tem escalas próximas, mas em outros datasets a diferença pode distorcer o resultado).
- **fit vs transform vs fit_transform**:
  - `fit`: aprende parâmetros (no treino).
  - `transform`: aplica o aprendido (em dados novos).
  - `fit_transform`: faz os dois (só no treino — **nunca em inferência**, senão você reaprende os parâmetros e perde a consistência).

---

## 3. Possíveis perguntas que podem cair (e como responder no código)

### P1) "Como mudar o nº de clusters fixo, sem usar o cotovelo?"
No `cluster_iris (2).py`, substitua a linha:
```python
cluster_model = KMeans(n_clusters=numero_clusters_otimo, random_state=42).fit(dados_norm)
```
por algo como `n_clusters=4` (ou o valor desejado). Pode-se também remover todo o bloco do cálculo de distorção/distâncias.

### P2) "Como mudar a métrica de distância (ex: Manhattan)?"
Em `cluster_iris (2).py`, dentro do `cdist(...)`, troque `'euclidean'` por `'cityblock'` (Manhattan), `'cosine'`, etc.
**Atenção:** o `KMeans` do sklearn **só usa euclidiana internamente**. Para realmente clusterizar com outra métrica, é preciso trocar por `KMedoids` (do `sklearn_extra`) ou outro algoritmo. A troca em `cdist` afeta apenas o cálculo da distorção.

### P3) "Quero apresentar a estrutura mas mudar a posição da coluna 'class' para a primeira. Como faço?"
Em `descritor_cluster (1).py`, depois do `join`, reorganize:
```python
cluster = cluster[['class','sepal_length','sepal_width','petal_length','petal_width']]
```

### P4) "Como classificar várias flores de uma vez na inferência?"
Em `iris_inferencia.py`, basta colocar várias listas dentro de `nova_flor`:
```python
nova_flor = [[6.4, 2.8, 5.6, 2.1],
             [5.1, 3.5, 1.4, 0.2],
             [6.0, 3.0, 4.8, 1.8]]
```
O `.predict()` já devolve um array com um cluster para cada linha.

### P5) "Como mudar o separador do CSV?"
Em `cluster_iris (2).py`, na linha `pd.read_csv('iris.csv', sep=';')`, troque `';'` por `','` (vírgula), `'\t'` (tab), etc.

### P6) "Por que usar `transform` na inferência e não `fit_transform`?"
Porque `fit_transform` reaprenderia o min/max da nova flor (uma única amostra), gerando uma normalização errada. O correto é manter os parâmetros do treino — por isso o normalizador é salvo com `pickle`.

### P7) "Como salvar o modelo em outro formato (ex: joblib)?"
```python
import joblib
joblib.dump(cluster_model, 'cluster_iris.joblib')
cluster_model = joblib.load('cluster_iris.joblib')
```
`joblib` é mais eficiente que `pickle` para objetos grandes do sklearn.

### P8) "Como mostrar o gráfico do cotovelo?"
Basta descomentar o bloco em `cluster_iris (2).py`:
```python
fig, ax = plt.subplots()
ax.plot(K, distortions)
ax.set(xlabel='n Clusters', ylabel='Distorcoes')
ax.grid()
plt.show()
```

### P9) "Como mudar o intervalo de K testado?"
Trocar `K = range(1, dados.shape[0])` por, por exemplo, `K = range(2, 11)` para testar K de 2 a 10.
Obs: começar em 1 não faz muito sentido (1 cluster = todos os pontos juntos), e ir até `dados.shape[0]` é caro computacionalmente.

### P10) "Como saber a quantos clusters cada linha do treino pertence?"
Após treinar:
```python
print(cluster_model.labels_)
```

### P11) "E se eu quiser usar outro algoritmo, como DBSCAN ou Hierárquico?"
Substituir o KMeans por:
```python
from sklearn.cluster import DBSCAN
cluster_model = DBSCAN(eps=0.3, min_samples=5).fit(dados_norm)
```
ou
```python
from sklearn.cluster import AgglomerativeClustering
cluster_model = AgglomerativeClustering(n_clusters=3).fit(dados_norm)
```
Atenção: DBSCAN e Agglomerative **não têm `cluster_centers_`**, então o `descritor_cluster` precisaria ser adaptado.

### P12) "Como mudar o `random_state`?"
Trocar `random_state=42` por outro inteiro (ou `None` para resultado aleatório a cada execução). O 42 é só convenção — qualquer número fixo serve para reprodutibilidade.

### P13) "Como adicionar um novo atributo (ex: cor) à entrada?"
1. Adicionar a coluna no CSV.
2. Se for numérica, ela entra em `dados_num` automaticamente.
3. Se for categórica, incluir junto com `dados_cat` (mas `get_dummies` só aceita uma série; precisaria ajustar para aceitar várias).
4. Atualizar `columns_names` no `descritor_cluster` e no `iris_inferencia`.

### P14) "Por que normalizar antes de clusterizar?"
KMeans usa distância euclidiana. Atributos com escalas maiores (ex: peso em gramas: 0 a 5000) dominam atributos menores (ex: altura em metros: 0 a 2). Normalizar coloca todos no mesmo intervalo [0,1] para que tenham peso equivalente.

### P15) "O que significa `random_state=42` ter resultado diferente do `random_state=0`?"
KMeans inicializa os centróides aleatoriamente. Sementes diferentes geram inicializações diferentes, podendo levar a clusters ligeiramente diferentes (mínimos locais). Sempre fixar para garantir reprodutibilidade da prova/relatório.
