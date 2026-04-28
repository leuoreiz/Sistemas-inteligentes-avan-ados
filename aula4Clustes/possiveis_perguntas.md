# Possíveis Perguntas — `cluster_iris.py`

Banco de questões no estilo "como você modificaria o código para...". Cada pergunta vem com a **resposta** e o **trecho de código** correspondente.

---

## 🟢 BLOCO 1 — Leitura e estrutura dos dados

### P1. O CSV está separado por vírgula em vez de ponto-e-vírgula. Como mudar?
**Resposta:** alterar o parâmetro `sep` na linha 11.
```python
dados = pd.read_csv('iris.csv', sep=',')
```

### P2. Como mudar o arquivo lido para `iris2.csv`?
```python
dados = pd.read_csv('iris2.csv', sep=';')
```

### P3. Como saber quantas linhas e colunas a base tem?
```python
print(dados.shape)            # tupla (linhas, colunas)
print(dados.shape[0])         # só nº de linhas
print(dados.shape[1])         # só nº de colunas
```

### P4. Como visualizar as 5 primeiras linhas?
```python
print(dados.head())
```

### P5. E se a coluna alvo se chamasse `especie` em vez de `class`?
Substituir todas as referências:
```python
dados_num = dados.drop(columns=['especie'])
dados_cat = dados['especie']
```

---

## 🟢 BLOCO 2 — Normalização

### P6. Como normalizar para o intervalo [-1, 1] em vez de [0, 1]?
```python
scaler = MinMaxScaler(feature_range=(-1, 1))
```

### P7. Como usar **padronização** (média 0, desvio 1) em vez de MinMax?
Trocar o normalizador:
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
```

### P8. Como mudar o nome do arquivo onde o normalizador é salvo?
```python
pickle.dump(normalizador, open('meu_scaler.pkl', 'wb'))
```

### P9. Como **carregar** o normalizador salvo em outro script?
```python
import pickle
normalizador = pickle.load(open('normalizador_iris.pkl', 'rb'))
dados_novos_norm = normalizador.transform(dados_novos)
```

### P10. Por que existe o erro de chamar `fit_transform` depois de `fit`?
Porque `fit_transform` re-treina o scaler, descartando o `fit` anterior. O correto seria:
```python
dados_num_norm = normalizador.transform(dados_num)   # só transformar
```

### P11. Como aplicar One-Hot SEM gerar a primeira coluna (evita multicolinearidade)?
```python
dados_cat_norm = pd.get_dummies(dados_cat, prefix_sep='_', dtype=int, drop_first=True)
```

### P12. Como o resultado ficaria como True/False em vez de 0/1?
Remover `dtype=int`:
```python
dados_cat_norm = pd.get_dummies(dados_cat, prefix_sep='_')
```

---

## 🟢 BLOCO 3 — Junção dos dados

### P13. Como mudar a posição das colunas categóricas para virem ANTES das numéricas?
Inverter a ordem do `join`:
```python
dados_norm = dados_cat_norm.join(dados_num_norm)
```

### P14. Como juntar usando `pd.concat` em vez de `.join`?
```python
dados_norm = pd.concat([dados_num_norm, dados_cat_norm], axis=1)
```

### P15. Como reordenar manualmente a apresentação das colunas?
```python
dados_norm = dados_norm[['petal_length', 'petal_width',
                         'sepal_length', 'sepal_width',
                         'class_Iris-setosa', 'class_Iris-versicolor', 'class_Iris-virginica']]
```

### P16. Como remover uma coluna específica do DataFrame final?
```python
dados_norm = dados_norm.drop(columns=['sepal_width'])
```

---

## 🟢 BLOCO 4 — KMeans e hiperparametrização

### P17. Como testar k de 1 até 10 em vez de até `dados.shape[0]`?
```python
K = range(1, 11)        # 1 a 10 (lembre que o range vai até fim-1)
```

### P18. Como mudar a semente aleatória do KMeans?
```python
cluster_model = KMeans(n_clusters=i, random_state=0).fit(dados_norm)
```

### P19. Por que usar `random_state=42`?
Para **reprodutibilidade**: a inicialização dos centróides é aleatória; fixando a semente, o resultado é igual em qualquer execução. (O número 42 é convenção, qualquer inteiro vale.)

### P20. Como CALCULAR a distorção (parte que ficou faltando)?

**Forma 1 — usando o atributo `inertia_` do próprio KMeans:**
```python
distortions.append(cluster_model.inertia_)
```

**Forma 2 — calculando manualmente com `cdist`:**
```python
distancias = cdist(dados_norm, cluster_model.cluster_centers_, 'euclidean')
distorcao = np.sum(np.min(distancias, axis=1)) / dados_norm.shape[0]
distortions.append(distorcao)
```

### P21. Como plotar o gráfico do **método do cotovelo (Elbow)**?
```python
plt.plot(K, distortions, 'bx-')
plt.xlabel('Número de clusters (k)')
plt.ylabel('Distorção')
plt.title('Método do Cotovelo')
plt.show()
```

### P22. Como saber a qual cluster cada flor foi atribuída?
```python
print(cluster_model.labels_)
```

### P23. Como ver as coordenadas dos centróides?
```python
print(cluster_model.cluster_centers_)
```

### P24. Como prever o cluster de uma flor nova?
```python
nova_flor = [[5.1, 3.5, 1.4, 0.2, 1, 0, 0]]   # 4 atributos + one-hot da classe
cluster_model.predict(nova_flor)
```

### P25. Como trocar o algoritmo K-Means por **DBSCAN** (também não supervisionado)?
```python
from sklearn.cluster import DBSCAN
cluster_model = DBSCAN(eps=0.3, min_samples=5).fit(dados_norm)
```

### P26. Como trocar a métrica de distância para **Manhattan**?
No `cdist`:
```python
cdist(dados_norm, cluster_model.cluster_centers_, 'cityblock')
```
*(O KMeans em si só funciona bem com Euclidiana — para outras métricas use `KMedoids`.)*

---

## 🟢 BLOCO 5 — Conceituais

### P27. Por que esse modelo é "não supervisionado"?
Porque **não usamos a coluna `class` como rótulo de treino**. O algoritmo agrupa as flores apenas pela semelhança entre os atributos, sem saber a espécie real.

### P28. Por que normalizar antes de clusterizar?
Porque o K-Means usa **distância Euclidiana**, e atributos com escalas maiores (ex.: `sepal_length` em cm vs. uma variável em mm) dominariam o cálculo. Normalizando, todas as variáveis pesam igual.

### P29. Por que aplicar One-Hot na coluna `class` se não vamos usá-la como rótulo?
No script atual, ela acaba virando mais um conjunto de features que o KMeans considera. **Em um cenário real de aprendizado não supervisionado puro, NÃO incluiríamos a classe** — ela seria reservada apenas para validar os clusters depois (ex.: comparar `labels_` com a classe real).

### P30. O que é "distorção" no contexto do KMeans?
É a **soma das distâncias ao quadrado** de cada ponto até o centróide do seu cluster (também chamada de *inércia* ou *WCSS — Within-Cluster Sum of Squares*). Quanto menor, mais compactos os clusters.

### P31. O que é o "método do cotovelo"?
Técnica para escolher o k ótimo: plota-se a distorção em função de k. O ponto onde a curva "dobra" (forma um cotovelo) sugere o melhor k — adicionar mais clusters depois desse ponto traz pouca melhora.

### P32. Por que `range(1, dados.shape[0])` é uma má ideia na prática?
Porque testaria k = 1 até k = 149, treinando 149 modelos. O método do cotovelo só faz sentido com k pequeno (geralmente 1 a 10 ou 1 a 15) — além disso, k igual ao nº de amostras dá distorção zero (cada ponto é seu próprio cluster).

### P33. Diferença entre `fit`, `transform` e `fit_transform`?
- `fit`: aprende os parâmetros (ex.: min/max).
- `transform`: aplica a transformação usando o que foi aprendido.
- `fit_transform`: faz os dois numa única chamada.
**Regra prática:** use `fit_transform` no treino e só `transform` em dados novos.

### P34. Para que serve o `pickle`?
Para **persistir** (salvar em disco) objetos Python — modelos, scalers, encoders — para reuso futuro sem precisar treiná-los novamente.

---

## 🔴 BLOCO 6 — Pegadinhas comuns em prova

### P35. O que `dados.shape[0]` retorna na base Iris?
Geralmente **150** (número de flores). `shape[1]` = 5 (4 atributos + 1 classe).

### P36. `range(1, 10)` gera quais valores?
1, 2, 3, 4, 5, 6, 7, 8, 9 — **NÃO inclui o 10**.

### P37. Após `pd.get_dummies` na coluna `class`, quantas novas colunas surgem?
**3** colunas: `class_Iris-setosa`, `class_Iris-versicolor`, `class_Iris-virginica`.

### P38. `'wb'` vs `'rb'` no `open()`?
- `'wb'` = write binary (escrever em binário) → usado com `pickle.dump`.
- `'rb'` = read binary (ler em binário) → usado com `pickle.load`.

### P39. O que acontece se eu esquecer `random_state` no KMeans?
Cada execução pode produzir clusters ligeiramente diferentes (a inicialização dos centróides é aleatória).
