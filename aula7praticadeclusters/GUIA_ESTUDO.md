# Guia de Estudo — Clusterização Boston Housing (KMeans)

Documento de apoio aos três scripts da pasta:
- `cluster_housing.py` — treina o modelo de clusters (item 2 do exercício)
- `descritor_cluster_housing.py` — descreve cada cluster (item 3 do exercício)
- `housing_inferencia.py` — usa o modelo para classificar um imóvel novo (item 4 do exercício)

Dataset: **HousingData.csv** (Boston Housing, descrito em https://www.kaggle.com/code/prasadperera/the-boston-housing-dataset)

---

## 0. As 14 colunas do Boston Housing

| Coluna | Significado |
|---|---|
| **CRIM** | Taxa de criminalidade per capita por cidade |
| **ZN** | Proporção de terrenos residenciais com lotes > 25.000 sq.ft |
| **INDUS** | Proporção de hectares comerciais não-varejo |
| **CHAS** | 1 se a área faz divisa com o Rio Charles, 0 caso contrário (dummy) |
| **NOX** | Concentração de óxido nítrico (poluição do ar) |
| **RM** | Média de quartos por imóvel |
| **AGE** | % de unidades construídas antes de 1940 |
| **DIS** | Distância ponderada a 5 centros de emprego de Boston |
| **RAD** | Índice de acessibilidade a rodovias radiais |
| **TAX** | Imposto territorial por US$ 10.000 |
| **PTRATIO** | Razão aluno-professor por cidade |
| **B** | 1000(Bk - 0.63)² — proporção de população negra por cidade |
| **LSTAT** | % de população de baixa renda |
| **MEDV** | Valor mediano das casas (US$ 1.000) — geralmente o "alvo" |

> Observação: o CSV tem células com `NA` (CRIM, ZN, INDUS, CHAS, AGE, LSTAT). No script tratamos com `fillna(mediana)`.

---

## 1. Dicionário de funções e bibliotecas usadas

### `pandas` (pd)
| Função | O que faz |
|---|---|
| `pd.read_csv(arquivo, sep=',')` | Lê um arquivo CSV. `sep` define o separador (vírgula no Boston, ponto-e-vírgula na Iris). |
| `pd.DataFrame(dados, columns=...)` | Cria uma tabela (DataFrame) a partir de um array, atribuindo nomes às colunas. |
| `df.copy()` | Devolve uma cópia independente do DataFrame. |
| `df.drop(columns=['x'])` | Retorna o DataFrame **sem** a(s) coluna(s) listada(s). |
| `df['col']` | Acessa uma única coluna (vira uma Series). |
| `df.fillna(valor)` | Preenche valores ausentes (NaN) com o valor informado. Pode receber `df.median()` para imputar com a mediana coluna a coluna. |
| `df.median(numeric_only=True)` | Mediana de cada coluna numérica. |
| `df.shape` | `(linhas, colunas)`. `df.shape[0]` = nº de linhas. |
| `df.columns` | Nomes das colunas. |
| `df.round(n)` | Arredonda valores para `n` casas decimais. |
| `pd.get_dummies(serie, prefix_sep='_', dtype=int)` | Aplica **One-Hot Encoding**. *(Não usamos no Boston pois CHAS já é 0/1, mas vale conhecer.)* |
| `pd.from_dummies(df)` | Operação inversa do `get_dummies`. |
| `df1.join(df2)` | Une dois DataFrames lado a lado. |
| `pd.concat([df1, df2])` | Empilha DataFrames (vertical por padrão; horizontal com `axis=1`). |

### `sklearn.preprocessing.MinMaxScaler`
| Método | O que faz |
|---|---|
| `MinMaxScaler()` | Instancia o normalizador. |
| `.fit(dados)` | Aprende o **mínimo** e o **máximo** de cada coluna. |
| `.transform(dados)` | Aplica `(x - min) / (max - min)` → resultado entre 0 e 1. |
| `.fit_transform(dados)` | Faz `fit` e `transform` de uma vez (use **só no treino**). |
| `.inverse_transform(dados_normalizados)` | Desfaz a normalização, retornando aos valores originais. |

### `sklearn.cluster.KMeans`
| Atributo / Método | O que faz |
|---|---|
| `KMeans(n_clusters=k, random_state=42)` | Cria o modelo com `k` clusters. `random_state` garante reprodutibilidade. |
| `.fit(dados)` | Treina (encontra os centróides). |
| `.predict(dados_novos)` | Retorna o nº do cluster ao qual cada nova instância pertence. |
| `.cluster_centers_` | Matriz com as coordenadas dos centróides (linhas = clusters, colunas = atributos). |
| `.labels_` | Vetor com o cluster atribuído a cada ponto de treino. |
| `.inertia_` | Soma das distâncias quadradas ao centróide mais próximo (medida interna de erro). |

### `scipy.spatial.distance.cdist`
| Função | O que faz |
|---|---|
| `cdist(A, B, 'euclidean')` | Matriz de distâncias entre cada ponto de A e cada ponto de B. Outras métricas: `'cityblock'` (Manhattan), `'cosine'`, `'minkowski'`. |

### `numpy` (np)
| Função | O que faz |
|---|---|
| `np.min(matriz, axis=1)` | Menor valor de cada **linha** (axis=1) ou **coluna** (axis=0). |
| `np.max(lista)` | Maior valor da estrutura. |
| `np.unique(arr, return_counts=True)` | Valores únicos + quantidade de cada um (usado para contar imóveis por cluster). |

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
| `plt.subplots()` | Cria figura e eixos. |
| `ax.plot(x, y)` | Desenha linha. |
| `ax.set(xlabel=..., ylabel=...)` | Define rótulos dos eixos. |
| `ax.grid()` | Adiciona grade. |
| `plt.show()` | Exibe o gráfico. |

---

## 2. Conceitos-chave

- **Aprendizado não supervisionado**: o modelo agrupa dados **sem rótulos**. KMeans é o exemplo clássico.
- **Centróide**: ponto médio que representa o "centro" de um cluster.
- **Distorção**: média das distâncias mínimas entre cada ponto e seu centróide. Quanto **menor**, melhor — mas com K=N (um cluster por ponto) ela vai a zero, então existe um equilíbrio.
- **Método do Cotovelo (Elbow)**: plota distorção × K e procura o "joelho" da curva.
- **Cotovelo matemático (no código)**: traça-se a reta entre o primeiro e o último ponto da curva e escolhe-se o K mais distante dessa reta — automatiza a escolha sem precisar olhar o gráfico.
- **Normalização Min-Max**: coloca todos os atributos no intervalo [0,1]. Crucial no Boston, onde **TAX vai de ~187 a ~711** e **CRIM vai de 0.006 a ~89** — sem normalizar, TAX dominaria a distância euclidiana.
- **Imputação de NA**: estratégia para preencher ausentes (média, mediana, moda, KNN). Aqui usamos a **mediana** porque várias colunas do Boston têm cauda longa (CRIM é o caso clássico).
- **fit vs transform vs fit_transform**:
  - `fit` aprende parâmetros (no treino).
  - `transform` aplica o aprendido (em dados novos).
  - `fit_transform` faz os dois (só no treino — **nunca em inferência**).

---

## 3. Possíveis perguntas que podem cair (e como responder no código)

### P1) "Quero mudar o nº de clusters fixo, sem usar o cotovelo. Como faço?"
Em `cluster_housing.py`, troque a linha:
```python
cluster_model = KMeans(n_clusters=numero_clusters_otimo, random_state=42).fit(dados_norm)
```
por algo como `n_clusters=4`. Pode até remover todo o bloco de distorção/distâncias se não for usado.

### P2) "Quero apresentar a estrutura, mas mudar a posição da coluna `MEDV` (preço) para a primeira. Como faço?"
Em `descritor_cluster_housing.py`, depois de montar `cluster`, basta reordenar:
```python
cluster = cluster[['MEDV', 'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM',
                   'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']]
print(cluster)
```
Ou, se quiser mudar **antes** de desnormalizar, é necessário também trocar a ordem em `columns_names` — o normalizador foi treinado numa ordem específica e o `inverse_transform` usa as posições, não os nomes.

### P3) "Quero mudar a métrica de distância (ex: Manhattan)."
Em `cluster_housing.py`, dentro do `cdist(...)`, troque `'euclidean'` por `'cityblock'` (Manhattan), `'cosine'`, etc.
**Atenção:** o `KMeans` do sklearn **só usa euclidiana internamente**. Trocar em `cdist` afeta apenas o cálculo da distorção. Para clusterizar de fato com outra métrica, use `KMedoids` (do `sklearn_extra`).

### P4) "Como classificar vários imóveis de uma vez na inferência?"
Em `housing_inferencia.py`, basta colocar várias listas dentro de `novo_imovel`:
```python
novo_imovel = [
    [0.05, 18, 2.31, 0, 0.538, 6.5, 65, 4.09, 1, 296, 15.3, 396.9, 5.0, 24.0],
    [0.20, 0,  7.07, 0, 0.469, 7.2, 78, 4.97, 2, 242, 17.8, 392.8, 4.0, 30.0],
]
```
O `.predict()` devolve um array com um cluster para cada linha.

### P5) "Como mudar o separador do CSV?"
Em `cluster_housing.py`, na linha `pd.read_csv('HousingData.csv', sep=',')`, troque `','` por `';'`, `'\t'` (tab), etc.

### P6) "Por que usar `transform` na inferência e não `fit_transform`?"
Porque `fit_transform` reaprenderia o min/max só com a nova amostra, gerando uma normalização errada (com 1 imóvel, min=max → divisão por zero ou tudo zerado). O correto é manter os parâmetros do treino — por isso o normalizador é salvo com `pickle`.

### P7) "Como tratar os valores NA do Boston Housing de outra forma?"
Hoje usamos `dados.fillna(dados.median(numeric_only=True))`. Alternativas:
- **Remover linhas com NA**: `dados = dados.dropna()` (perde-se ~120 linhas no Boston).
- **Imputar com a média**: `dados = dados.fillna(dados.mean(numeric_only=True))`.
- **Imputador do sklearn**: `from sklearn.impute import SimpleImputer`.

### P8) "Como salvar o modelo em outro formato (ex: joblib)?"
```python
import joblib
joblib.dump(cluster_model, 'cluster_housing.joblib')
cluster_model = joblib.load('cluster_housing.joblib')
```
`joblib` é mais eficiente que `pickle` para objetos grandes do sklearn.

### P9) "Como mostrar o gráfico do cotovelo?"
Basta descomentar o bloco em `cluster_housing.py`:
```python
fig, ax = plt.subplots()
ax.plot(K, distortions)
ax.set(xlabel='n Clusters', ylabel='Distorcoes')
ax.grid()
plt.show()
```

### P10) "Como mudar o intervalo de K testado?"
Trocar `K = range(1, 21)` por outra faixa, por exemplo `range(2, 11)`. Começar em 1 não faz muito sentido (1 cluster = todos os pontos juntos), e ir até `dados.shape[0]` (=506) é caríssimo.

### P11) "Como saber a qual cluster cada imóvel do treino pertence?"
Após treinar:
```python
print(cluster_model.labels_)
```
Ou, para juntar com o DataFrame original:
```python
dados['cluster'] = cluster_model.labels_
print(dados.head())
```

### P12) "E se eu quiser usar outro algoritmo (DBSCAN, Hierárquico)?"
```python
from sklearn.cluster import DBSCAN
cluster_model = DBSCAN(eps=0.3, min_samples=5).fit(dados_norm)
```
ou
```python
from sklearn.cluster import AgglomerativeClustering
cluster_model = AgglomerativeClustering(n_clusters=4).fit(dados_norm)
```
**Atenção:** DBSCAN e Agglomerative não têm `cluster_centers_`, então o `descritor_cluster_housing.py` precisaria ser adaptado (ex: calcular a média dos pontos de cada cluster manualmente).

### P13) "Como mudar o `random_state`?"
Trocar `random_state=42` por outro inteiro (ou `None` para resultado aleatório a cada execução). O 42 é só convenção — qualquer número fixo serve para reprodutibilidade.

### P14) "Como remover uma coluna do treino (ex: tirar MEDV porque é o 'alvo')?"
Antes de normalizar, em `cluster_housing.py`:
```python
dados_num = dados.drop(columns=['MEDV'])
```
E em `descritor_cluster_housing.py` e `housing_inferencia.py`, retirar `'MEDV'` de `columns_names` e dos exemplos. Tudo precisa ficar consistente — se treinou com 13 colunas, a inferência precisa enviar 13 colunas.

### P15) "Como adicionar um novo atributo (ex: 'POPULACAO')?"
1. Adicionar a coluna no CSV.
2. Se for numérica, ela entra automaticamente em `dados_num` (já que copiamos tudo).
3. Atualizar `columns_names` em `descritor_cluster_housing.py` e em `housing_inferencia.py`.
4. Adicionar o valor correspondente no `novo_imovel`.
5. Retreinar (executar `cluster_housing.py` de novo).

### P16) "Por que normalizar antes de clusterizar?"
KMeans usa distância euclidiana. No Boston, **TAX vai até ~711** e **NOX vai até ~0.87**: sem normalizar, a coluna TAX engole todo o cálculo de distância e os clusters viram fatias horizontais de imposto, ignorando os outros atributos. Normalizar coloca todos no mesmo intervalo [0,1], com peso equivalente.

### P17) "Como descrever os clusters de um jeito ainda mais legível (ex: ordenar por preço)?"
Em `descritor_cluster_housing.py`, depois de montar `cluster`:
```python
cluster = cluster.sort_values('MEDV', ascending=False)
print(cluster)
```
Os clusters mais caros aparecem primeiro.

### P18) "Como exportar a descrição dos clusters para CSV?"
```python
cluster.to_csv('descricao_clusters.csv', index_label='cluster')
```

### P19) "Por que CHAS não foi tratado com one-hot?"
Porque já vem como **0/1**, que é exatamente o formato que o one-hot produziria para uma binária. Se fosse multicategórica (ex: bairro = A/B/C), aí precisaria do `pd.get_dummies`.

### P20) "Como o `cluster_centers_` de uma feature binária (CHAS) deve ser interpretado?"
Como ela está normalizada para [0,1] e CHAS já era 0 ou 1, o min/max do scaler é 0/1 — então a normalização não muda nada. O centróide vai sair como uma **proporção**: 0.07 = 7% dos imóveis daquele cluster fazem divisa com o Rio Charles. No descritor, esse valor pode ser arredondado para 0/1 com `.round(0).astype(int)` se quiser uma "descrição binária" do cluster.
