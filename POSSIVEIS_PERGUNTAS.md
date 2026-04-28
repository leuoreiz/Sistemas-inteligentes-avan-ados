# Banco de Possíveis Perguntas — Sistemas Inteligentes Avançados

Cada pergunta tem **resposta** + **referência** ao arquivo/linha onde o conceito aparece. Use junto com [GUIA_GERAL_DO_SEMESTRE.md](GUIA_GERAL_DO_SEMESTRE.md).

> **Legenda dos blocos:**
> - 🟢 **Conceitual**: você precisa saber explicar.
> - 🟡 **Modificação de código**: "como mudar X para Y?".
> - 🔴 **Pegadinha**: parece simples mas tem armadilha.

---

# PARTE 1 — PRÉ-PROCESSAMENTO (aulas 01, 02, 03)

## 🟢 Conceituais

### Q1. Por que precisamos pré-processar os dados antes de treinar um modelo de ML?
- Algoritmos só entendem números.
- Escalas diferentes fazem o modelo dar mais peso à variável de maior magnitude.
- Categorias precisam virar números sem inventar uma ordem inexistente.

📎 [aula 01&02/RESUMO_ESTUDOS.md:11-13](aula 01&02/RESUMO_ESTUDOS.md#L11-L13)

### Q2. Diferencie variável **escalar discreta** × **escalar contínua** × **categórica nominal** × **categórica ordinal**.
| Tipo | Definição | Exemplo |
|---|---|---|
| Escalar discreta | Valores contáveis (geralmente inteiros) | Nº de filhos |
| Escalar contínua | Qualquer valor num intervalo | Altura |
| Categórica nominal | Sem ordem | Estado civil |
| Categórica ordinal | Com ordem | Nível escolar |

📎 [aula 01&02/RESUMO_ESTUDOS.md:17-31](aula 01&02/RESUMO_ESTUDOS.md#L17-L31)

### Q3. **CEP é um número?**
**Não** — é categórico, mesmo sendo composto por dígitos. Não faz sentido somar/calcular média de CEP. 📎 [aula 01&02/RESUMO_ESTUDOS.md:31](aula 01&02/RESUMO_ESTUDOS.md#L31)

### Q4. Qual a fórmula do Min-Max Scaler?
```
X_norm = (X - X_min) / (X_max - X_min)
```
📎 [aula 01&02/RESUMO_ESTUDOS.md:42](aula 01&02/RESUMO_ESTUDOS.md#L42)

### Q5. O Min-Max Scaler é sensível a outliers? Por quê?
**Sim**. Um único valor extremo "espreme" todos os outros perto de zero porque ele vira o `X_max`. 📎 [aula 01&02/RESUMO_ESTUDOS.md:50](aula 01&02/RESUMO_ESTUDOS.md#L50)

### Q6. O que é **data leakage** no contexto de normalização?
Quando os parâmetros (min, max) são calculados usando o conjunto de teste — informação do teste "vaza" para o treino. A regra é `fit` **só no treino**, e `transform` no teste/produção. 📎 [aula 01&02/RESUMO_ESTUDOS.md:51](aula 01&02/RESUMO_ESTUDOS.md#L51) e [aula03/exercicio2_pandas.py:325-331](aula03/exercicio2_pandas.py#L325-L331)

### Q7. Diferença entre **Label Encoding** e **One-Hot Encoding**? Quando usar cada um?
- **Label Encoding** → 1 inteiro por categoria, **uma só coluna**. Usar em **ordinais**.
- **One-Hot Encoding** → 1 coluna binária por categoria. Usar em **nominais**.

Erro comum: usar Label em nominal cria uma ordem falsa. 📎 [aula 01&02/RESUMO_ESTUDOS.md:60-62](aula 01&02/RESUMO_ESTUDOS.md#L60-L62)

### Q8. Diferença entre `fit`, `transform` e `fit_transform`?
- `fit` → aprende parâmetros (min/max, centróides).
- `transform` → aplica os parâmetros já aprendidos.
- `fit_transform` → faz os dois (use **só no treino**).

📎 [aula4Clustes/possiveis_perguntas.md:202-206](aula4Clustes/possiveis_perguntas.md#L202-L206)

### Q9. Por que salvar o normalizador com **pickle**?
Para usar os **mesmos** min/max em produção. Se criasse um novo scaler nos dados novos, os parâmetros mudariam e a normalização ficaria inconsistente. 📎 [aula 01&02/RESUMO_ESTUDOS.md:96](aula 01&02/RESUMO_ESTUDOS.md#L96), [aula 01&02/normalizar_nova_instancia.py:5](aula 01&02/normalizar_nova_instancia.py#L5)

### Q10. Diferença entre `'wb'` e `'rb'` no `open()`?
- `'wb'` → write binary, usado com `pickle.dump`.
- `'rb'` → read binary, usado com `pickle.load`.

📎 [aula4Clustes/possiveis_perguntas.md:225-226](aula4Clustes/possiveis_perguntas.md#L225-L226)

## 🟡 Modificação de código

### Q11. Como ler um CSV com separador `;` e vírgula como decimal?
```python
df = pd.read_csv('arquivo.csv', sep=';', decimal=',')
```
📎 [aula 01&02/RESUMO_ESTUDOS.md:163-164](aula 01&02/RESUMO_ESTUDOS.md#L163-L164)

### Q12. Como normalizar para o intervalo `[-1, 1]` em vez de `[0, 1]`?
```python
scaler = MinMaxScaler(feature_range=(-1, 1))
```
📎 [aula03/exercicio2_pandas.py:228-232](aula03/exercicio2_pandas.py#L228-L232) (versão "na mão") · [aula4Clustes/possiveis_perguntas.md:43-45](aula4Clustes/possiveis_perguntas.md#L43-L45) (versão sklearn)

### Q13. Como trocar Min-Max por **padronização** (Z-score)?
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
```
📎 [aula4Clustes/possiveis_perguntas.md:50-53](aula4Clustes/possiveis_perguntas.md#L50-L53)

### Q14. Como aplicar Min-Max **na mão** (sem sklearn)?
```python
df_norm[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
```
Para reverter:
```python
df_orig[col] = df_norm[col] * (df[col].max() - df[col].min()) + df[col].min()
```
📎 [aula03/exercicio2_pandas.py:67-93](aula03/exercicio2_pandas.py#L67-L93)

### Q15. Como forçar uma ordem específica no Label Encoding (ex.: `F=1, M=0`)?
`pd.factorize` **não garante ordem alfabética**. Use `.map()`:
```python
df["sexo"] = df["sexo"].map({"F": 1, "M": 0})
```
📎 [aula03/exercicio2_pandas.py:242-249](aula03/exercicio2_pandas.py#L242-L249)

### Q16. Como aplicar `get_dummies` evitando a multicolinearidade (`drop_first`)?
```python
pd.get_dummies(df, columns=["sexo"], drop_first=True, dtype=int)
```
📎 [aula03/exercicio2_pandas.py:258](aula03/exercicio2_pandas.py#L258)

### Q17. Quero alinhar uma **nova instância** à estrutura `[cor_azul, cor_verde, cor_vermelho]` do treino. Como?
1. Aplicar `pd.get_dummies` na instância nova.
2. Usar `reindex(columns=colunas_treino, fill_value=0)` — equivalente ao `handle_unknown='ignore'` do sklearn.

```python
nova_alinhada = pd.get_dummies(nova).reindex(columns=colunas_treino, fill_value=0)
```
📎 [aula03/exercicio2_pandas.py:188-211](aula03/exercicio2_pandas.py#L188-L211)

### Q18. E se a nova instância vier com `cor='amarelo'` (categoria desconhecida)?
O `reindex` **descarta** `cor_amarelo` e mantém as outras cores em 0. 📎 [aula03/exercicio2_pandas.py:274-286](aula03/exercicio2_pandas.py#L274-L286)

### Q19. Como reverter um One-Hot de volta para a coluna categórica?
```python
df["cor"] = pd.from_dummies(df[["cor_azul", "cor_verde", "cor_vermelho"]], sep="_")
```
**Cuidado:** se os valores não forem 0/1 inteiros, arredonde antes:
```python
df_ohe.round(0).astype(int)
```
📎 [aula03/exercicio2_pandas.py:153-161](aula03/exercicio2_pandas.py#L153-L161) e [aula5clusters/descritor_cluster.py:80-83](aula5clusters/descritor_cluster.py#L80-L83)

## 🔴 Pegadinhas

### Q20. O código abaixo está errado. Por quê?
```python
scaler.fit(dados)
dados_norm = scaler.fit_transform(dados)   # <-- aqui
```
**Resposta:** `fit_transform` **re-treina** o scaler, jogando fora o `fit` anterior. O correto seria `scaler.transform(dados)`. 📎 [aula 01&02/normalizacao.py:14-20](aula 01&02/normalizacao.py#L14-L20) e [aula 01&02/RESUMO_ESTUDOS.md:99-101](aula 01&02/RESUMO_ESTUDOS.md#L99-L101)

### Q21. `range(1, 10)` gera quais valores?
**1, 2, 3, 4, 5, 6, 7, 8, 9** — NÃO inclui o 10. 📎 [aula4Clustes/possiveis_perguntas.md:218](aula4Clustes/possiveis_perguntas.md#L218)

### Q22. Por que `pd.factorize` deu `F=0, M=1` em vez de `F=1, M=0`?
Porque ele usa a **ordem de aparição no DataFrame**, não a ordem alfabética. Use `.map()` se quiser ordem fixa. 📎 [aula03/exercicio2_pandas.py:103-105](aula03/exercicio2_pandas.py#L103-L105)

### Q23. `df.iloc[1]` × `df.iloc[[1]]` — qual a diferença?
- `df.iloc[1]` → **Series** (vetor da linha 1).
- `df.iloc[[1]]` → **DataFrame** com 1 linha (note os 2 colchetes).

Importa porque `pd.from_dummies` exige DataFrame. 📎 [aula03/exercicio2_pandas.py:313-316](aula03/exercicio2_pandas.py#L313-L316)

---

# PARTE 2 — CLUSTERIZAÇÃO COM K-MEANS (aulas 04, 05, 06)

## 🟢 Conceituais

### Q24. O que é **aprendizado não supervisionado**?
Treinar sem rótulos. O algoritmo encontra grupos pela similaridade entre os atributos. 📎 [aula4Clustes/possiveis_perguntas.md:184-185](aula4Clustes/possiveis_perguntas.md#L184-L185)

### Q25. Por que **normalizar antes de clusterizar**?
Porque o K-Means usa **distância euclidiana**. Atributos com escalas maiores dominam o cálculo. 📎 [aula4Clustes/possiveis_perguntas.md:187-188](aula4Clustes/possiveis_perguntas.md#L187-L188)

### Q26. O que é **distorção** (também chamada de inércia / WCSS)?
Soma dos quadrados (ou média) das distâncias entre cada ponto e o centróide do seu cluster. Quanto **menor**, mais compactos os clusters. 📎 [aula4Clustes/possiveis_perguntas.md:194](aula4Clustes/possiveis_perguntas.md#L194)

### Q27. O que é o **método do cotovelo (Elbow)**?
Plota distorção × `k`. O ponto onde a curva "dobra" é o `k` ótimo. 📎 [aula5clusters/GUIA_ESTUDO.md:119-123](aula5clusters/GUIA_ESTUDO.md#L119-L123)

### Q28. Como o código encontra o cotovelo **sem olhar o gráfico**?
1. Traça uma reta entre o primeiro e o último ponto da curva.
2. Calcula a distância perpendicular de cada ponto até essa reta.
3. O ponto com a **maior distância** é o cotovelo.

Fórmula: `d = |(yn-y0)·x − (xn-x0)·y + xn·y0 − yn·x0| / √((yn-y0)² + (xn-x0)²)`. 📎 [aula5clusters/cluster_iris (1).py:124-158](aula5clusters/cluster_iris (1).py#L124-L158)

### Q29. O que é um **centróide**?
"Centro de massa" de um cluster — uma coordenada média por atributo. Acessível via `cluster_model.cluster_centers_`. 📎 [aula5clusters/GUIA_ESTUDO.md:131-133](aula5clusters/GUIA_ESTUDO.md#L131-L133)

### Q30. Para que serve `cluster_model.labels_`?
Vetor com o cluster atribuído a cada ponto do treino. 📎 [aula6clusters/GUIA_ESTUDO.md:44](aula6clusters/GUIA_ESTUDO.md#L44)

### Q31. Por que `random_state=42`?
KMeans inicializa centróides aleatoriamente. Fixar a semente garante **reprodutibilidade**. O número 42 é só convenção. 📎 [aula4Clustes/possiveis_perguntas.md:125-126](aula4Clustes/possiveis_perguntas.md#L125-L126)

### Q32. Por que `range(1, dados.shape[0])` é uma má ideia?
Treinaria 149 modelos no Iris. Com `k = N`, cada ponto é seu próprio cluster (distorção = 0). O cotovelo só faz sentido com `k` pequeno (1 a 10 ou 1 a 15). 📎 [aula4Clustes/possiveis_perguntas.md:199-200](aula4Clustes/possiveis_perguntas.md#L199-L200)

### Q33. Por que `transform` (e não `fit_transform`) na inferência?
Porque `fit_transform` reaprenderia o min/max **só com a amostra nova** (1 ponto → min=max → divisão por zero). 📎 [aula6clusters/GUIA_ESTUDO.md:127-128](aula6clusters/GUIA_ESTUDO.md#L127-L128)

### Q34. Para que serve o **descritor**?
Carregar o modelo salvo e desnormalizar os centróides para que possamos **interpretar** cada cluster em valores reais (cm, anos, dólares…). 📎 [aula5clusters/descritor_cluster.py:1-10](aula5clusters/descritor_cluster.py#L1-L10)

### Q35. Por que arredondar antes do `pd.from_dummies`?
Os centróides têm valores fracionados (ex.: 0.97, 0.03, 0.00). `pd.from_dummies` exige 0/1 inteiros. Por isso `.round(0).astype(int)`. 📎 [aula5clusters/descritor_cluster.py:80-83](aula5clusters/descritor_cluster.py#L80-L83)

### Q36. Por que aplicar One-Hot na coluna `class` se ela é o "rótulo"?
**Decisão didática.** Em um cenário não supervisionado **puro** não usaríamos a `class` no treino — ela serviria só para validar os clusters depois. 📎 [aula4Clustes/possiveis_perguntas.md:189-191](aula4Clustes/possiveis_perguntas.md#L189-L191)

## 🟡 Modificação de código

### Q37. Como mudar `k` fixo (sem usar o cotovelo)?
```python
cluster_model = KMeans(n_clusters=4, random_state=42).fit(dados_norm)
```
📎 [aula5clusters/GUIA_ESTUDO.md:139-147](aula5clusters/GUIA_ESTUDO.md#L139-L147)

### Q38. Como mudar a métrica do `cdist` para Manhattan?
```python
cdist(dados_norm, cluster_model.cluster_centers_, 'cityblock')
```
**Atenção:** o KMeans em si **só usa euclidiana** internamente. Para clusterizar com outra métrica, precisa de `KMedoids` (`sklearn_extra.cluster`). 📎 [aula4Clustes/possiveis_perguntas.md:172-178](aula4Clustes/possiveis_perguntas.md#L172-L178)

### Q39. Como trocar o KMeans por **DBSCAN**?
```python
from sklearn.cluster import DBSCAN
cluster_model = DBSCAN(eps=0.3, min_samples=5).fit(dados_norm)
```
**Atenção:** DBSCAN **não tem** `cluster_centers_` — o descritor precisa ser adaptado. 📎 [aula6clusters/GUIA_ESTUDO.md:159-169](aula6clusters/GUIA_ESTUDO.md#L159-L169)

### Q40. Como trocar para clusterização **hierárquica**?
```python
from sklearn.cluster import AgglomerativeClustering
cluster_model = AgglomerativeClustering(n_clusters=3).fit(dados_norm)
```
📎 [aula6clusters/GUIA_ESTUDO.md:165-167](aula6clusters/GUIA_ESTUDO.md#L165-L167)

### Q41. Como **plotar** o cotovelo (que está comentado)?
```python
fig, ax = plt.subplots()
ax.plot(K, distortions)
ax.set(xlabel='n Clusters', ylabel='Distorcoes')
ax.grid()
plt.show()
```
📎 [aula5clusters/cluster_iris (1).py:118-122](aula5clusters/cluster_iris (1).py#L118-L122) (no código está comentado)

### Q42. Como mudar o intervalo de `k` testado?
```python
K = range(2, 11)   # testa k = 2, 3, ..., 10
```
📎 [aula6clusters/GUIA_ESTUDO.md:148-150](aula6clusters/GUIA_ESTUDO.md#L148-L150)

### Q43. Como saber a qual cluster cada flor do treino foi atribuída?
```python
print(cluster_model.labels_)
```
📎 [aula4Clustes/possiveis_perguntas.md:152-153](aula4Clustes/possiveis_perguntas.md#L152-L153)

### Q44. Como classificar **várias** flores de uma vez na inferência?
```python
nova_flor = [
    [6.4, 2.8, 5.6, 2.1],
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 3.0, 4.8, 1.8],
]
```
📎 [aula6clusters/GUIA_ESTUDO.md:115-122](aula6clusters/GUIA_ESTUDO.md#L115-L122)

### Q45. Como mostrar **também** os atributos numéricos desnormalizados (não só a class)?
```python
resultado = atributos_num_desnorm.join(class_dataframe)
print(resultado)
```
📎 [aula5clusters/GUIA_ESTUDO.md:195-200](aula5clusters/GUIA_ESTUDO.md#L195-L200) — exatamente o que o descritor da aula 6 já faz em [aula6clusters/descritor_cluster (1).py:62-64](aula6clusters/descritor_cluster (1).py#L62-L64).

### Q46. Como salvar o modelo em **joblib** em vez de pickle?
```python
import joblib
joblib.dump(cluster_model, 'cluster_iris.joblib')
cluster_model = joblib.load('cluster_iris.joblib')
```
joblib é mais eficiente para objetos grandes do sklearn. 📎 [aula6clusters/GUIA_ESTUDO.md:130-135](aula6clusters/GUIA_ESTUDO.md#L130-L135)

## 🔴 Pegadinhas

### Q47. Após `pd.get_dummies(coluna_class)`, quantas colunas surgem?
**3** colunas no Iris: `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`. 📎 [aula4Clustes/possiveis_perguntas.md:221-222](aula4Clustes/possiveis_perguntas.md#L221-L222)

### Q48. Por que reordenar `columns_names` no descritor SEM reordenar no treino quebra tudo?
Porque o `inverse_transform` usa **posições**, não nomes. Se o normalizador foi treinado com `[sepal_length, sepal_width, petal_length, petal_width]` e você passa colunas em outra ordem, ele aplica o min/max errado em cada uma. 📎 [aula5clusters/GUIA_ESTUDO.md:184-193](aula5clusters/GUIA_ESTUDO.md#L184-L193)

### Q49. O que `dados.shape[0]` retorna na Iris?
**150** (nº de flores). `shape[1]` = 5 (4 atributos + 1 classe). 📎 [aula4Clustes/possiveis_perguntas.md:215-216](aula4Clustes/possiveis_perguntas.md#L215-L216)

### Q50. O que acontece se eu **esquecer** `random_state` no KMeans?
Cada execução pode produzir clusters levemente diferentes (centróides iniciais são aleatórios). 📎 [aula4Clustes/possiveis_perguntas.md:228-229](aula4Clustes/possiveis_perguntas.md#L228-L229)

### Q51. Erro: `pd.from_dummies` falha porque os valores são fracionários (0.97, 0.03…). Como resolver?
Arredondar antes:
```python
df.round(0).astype(int)
```
📎 [aula5clusters/descritor_cluster.py:80-83](aula5clusters/descritor_cluster.py#L80-L83)

---

# PARTE 3 — APLICAÇÃO PRÁTICA: BOSTON HOUSING (aula 07)

## 🟢 Conceituais

### Q52. O que é o Boston Housing dataset?
506 imóveis × 14 atributos numéricos. Cada cluster vira um "perfil de bairro" (caro/limpo, carente/poluído etc.). Descrição completa: https://www.kaggle.com/code/prasadperera/the-boston-housing-dataset 📎 [aula7praticadeclusters/exercicio.txt:1-9](aula7praticadeclusters/exercicio.txt#L1-L9) e [aula7praticadeclusters/GUIA_ESTUDO.md:13-29](aula7praticadeclusters/GUIA_ESTUDO.md#L13-L29)

### Q53. Por que no Boston **não** se usa One-Hot Encoding?
Porque **todas as colunas já são numéricas**. A coluna `CHAS` (Rio Charles) já vem como 0/1. 📎 [aula7praticadeclusters/cluster_housing.py:33-36](aula7praticadeclusters/cluster_housing.py#L33-L36) e [aula7praticadeclusters/GUIA_ESTUDO.md:245-246](aula7praticadeclusters/GUIA_ESTUDO.md#L245-L246)

### Q54. Como interpretar o centróide de uma feature binária como `CHAS` no descritor?
Como uma **proporção**: `CHAS = 0.07` significa que 7% dos imóveis daquele cluster fazem divisa com o rio. Pode arredondar para 0/1 se quiser uma descrição binária. 📎 [aula7praticadeclusters/GUIA_ESTUDO.md:248-249](aula7praticadeclusters/GUIA_ESTUDO.md#L248-L249)

### Q55. Por que tratar os `NA` com **mediana** em vez de média?
A mediana é mais robusta a outliers, e várias colunas do Boston têm cauda longa (CRIM é o caso clássico). 📎 [aula7praticadeclusters/cluster_housing.py:24-27](aula7praticadeclusters/cluster_housing.py#L24-L27) e [aula7praticadeclusters/GUIA_ESTUDO.md:116](aula7praticadeclusters/GUIA_ESTUDO.md#L116)

### Q56. Por que `range(1, 21)` é uma escolha melhor que `range(1, dados.shape[0])`?
506 modelos seria carríssimo. 1 a 20 é suficiente para enxergar o cotovelo. 📎 [aula7praticadeclusters/cluster_housing.py:84-85](aula7praticadeclusters/cluster_housing.py#L84-L85)

## 🟡 Modificação de código

### Q57. Como tratar os `NA` removendo as linhas em vez de imputar?
```python
dados = dados.dropna()
```
Perde-se ~120 linhas do Boston. 📎 [aula7praticadeclusters/GUIA_ESTUDO.md:163-164](aula7praticadeclusters/GUIA_ESTUDO.md#L163-L164)

### Q58. Como **remover MEDV** (preço) do treino para que ele não influencie os clusters?
Antes da normalização:
```python
dados_num = dados.drop(columns=['MEDV'])
```
E retirar `'MEDV'` de `columns_names` no descritor e na inferência. 📎 [aula7praticadeclusters/GUIA_ESTUDO.md:215-220](aula7praticadeclusters/GUIA_ESTUDO.md#L215-L220)

### Q59. Como **ordenar os clusters por preço** no descritor?
```python
cluster = cluster.sort_values('MEDV', ascending=False)
print(cluster)
```
📎 [aula7praticadeclusters/GUIA_ESTUDO.md:233-237](aula7praticadeclusters/GUIA_ESTUDO.md#L233-L237)

### Q60. Como **exportar** a descrição dos clusters para CSV?
```python
cluster.to_csv('descricao_clusters.csv', index_label='cluster')
```
📎 [aula7praticadeclusters/GUIA_ESTUDO.md:240-243](aula7praticadeclusters/GUIA_ESTUDO.md#L240-L243)

### Q61. Como mostrar quantos imóveis caíram em cada cluster?
```python
import numpy as np
labels, counts = np.unique(cluster_model.labels_, return_counts=True)
for lab, c in zip(labels, counts):
    print(f'Cluster {lab}: {c} imóveis')
```
📎 [aula7praticadeclusters/descritor_cluster_housing.py:82-86](aula7praticadeclusters/descritor_cluster_housing.py#L82-L86)

### Q62. Como classificar vários imóveis na inferência?
```python
novo_imovel = [
    [0.05, 18, 2.31, 0, 0.538, 6.5, 65, 4.09, 1, 296, 15.3, 396.9, 5.0, 24.0],
    [0.20, 0,  7.07, 0, 0.469, 7.2, 78, 4.97, 2, 242, 17.8, 392.8, 4.0, 30.0],
]
```
📎 [aula7praticadeclusters/GUIA_ESTUDO.md:147-153](aula7praticadeclusters/GUIA_ESTUDO.md#L147-L153)

### Q63. Como adicionar um novo atributo (ex.: `POPULACAO`)?
1. Adicionar no CSV.
2. Garantir que entra em `dados_num` (já entra automaticamente se for numérico).
3. Atualizar `columns_names` no **descritor** e na **inferência**.
4. Adicionar o valor correspondente em `novo_imovel`.
5. **Retreinar** (rodar `cluster_housing.py` de novo).

📎 [aula7praticadeclusters/GUIA_ESTUDO.md:222-227](aula7praticadeclusters/GUIA_ESTUDO.md#L222-L227)

## 🔴 Pegadinhas

### Q64. Sem normalizar o Boston, o que acontece nos clusters?
A coluna **TAX** (que vai até ~711) **engole** todas as outras na distância euclidiana. Os clusters viram "fatias horizontais de imposto". 📎 [aula7praticadeclusters/GUIA_ESTUDO.md:230](aula7praticadeclusters/GUIA_ESTUDO.md#L230)

### Q65. O Iris usa `sep=';'`. O Boston usa qual?
**`sep=','`** — vírgula. 📎 [aula7praticadeclusters/cluster_housing.py:19](aula7praticadeclusters/cluster_housing.py#L19)

---

# PARTE 4 — PERGUNTAS QUE INTEGRAM VÁRIAS AULAS (provão estilo "estudo de caso")

### Q66. Compare o pipeline da **aula 02** (`normalizacao.py`) com o da **aula 04+** (`cluster_iris.py`). O que mudou?
- Aula 02: trata **só os dados numéricos** com MinMax e salva o scaler.
- Aula 04+: separa numéricas × categóricas, **normaliza numéricas + One-Hot nas categóricas** e junta tudo num DataFrame único antes de treinar o KMeans.

📎 [aula 01&02/normalizacao.py:5-23](aula 01&02/normalizacao.py#L5-L23) vs [aula4Clustes/cluster_iris.py:23-79](aula4Clustes/cluster_iris.py#L23-L79)

### Q67. Compare a **aula 03** (`exercicio2_pandas.py`) com a **aula 04** (`cluster_iris.py`). Por que a aula 03 não usa sklearn?
Porque o exercício pedia para implementar Min-Max, Label e One-Hot **na mão** — entender o que está por baixo do `MinMaxScaler` e do `pd.get_dummies`. 📎 [aula03/aula3primeiro.txt:1-9](aula03/aula3primeiro.txt#L1-L9)

### Q68. Qual a diferença entre o descritor da **aula 05** e o da **aula 06**?
Quase nenhuma — a aula 06 só **junta** o numérico + class no print final, em vez de imprimir só a class:
```python
cluster = atributos_num_desnorm.join(class_dataframe)
```
📎 [aula6clusters/descritor_cluster (1).py:62-64](aula6clusters/descritor_cluster (1).py#L62-L64)

### Q69. Qual o "novo" da **aula 06** em relação à **aula 05**?
O **script de inferência** (`iris_inferencia.py`), que cobre o caso de uso "modelo em produção": entra um dado novo, sai a predição. 📎 [aula6clusters/iris_inferencia.py](aula6clusters/iris_inferencia.py)

### Q70. Compare a inferência da Iris (aula 06) com a do Boston (aula 07). Qual o passo extra que existe na Iris e não no Boston?
Na **Iris**, depois de normalizar a flor nova (4 colunas), é preciso **concatenar** com um DataFrame "molde" de 7 colunas e preencher as colunas one-hot da classe com 0:
```python
flor_nova_instancia = pd.concat([nova_flor_norm, flor_dataframe]).fillna(0)
```
No **Boston**, como já tudo é numérico, a inferência é direta:
```python
novo_imovel_norm = normalizador.transform(novo_imovel)
cluster_imovel = cluster_housing.predict(novo_imovel_norm)
```
📎 [aula6clusters/iris_inferencia.py:42-47](aula6clusters/iris_inferencia.py#L42-L47) vs [aula7praticadeclusters/housing_inferencia.py:61-74](aula7praticadeclusters/housing_inferencia.py#L61-L74)

### Q71. **Estudo de caso completo:** o professor te passa um CSV novo `clientes.csv` com colunas `idade, salario, regiao` (regiao = N/S/L/O). Descreva passo a passo o pipeline que você faria.
1. Ler com cuidado de separador/decimal: `pd.read_csv('clientes.csv', sep=';', decimal=',')`.
2. Tratar `NA` se houver (ex.: `df.fillna(df.median(numeric_only=True))`).
3. Separar numéricas (`idade`, `salario`) × categóricas (`regiao`).
4. `MinMaxScaler` nas numéricas → `pickle.dump`.
5. `pd.get_dummies` na `regiao`.
6. `join` numérico + categórico.
7. Loop de `k = 1..20` calculando distorção.
8. Cotovelo matemático → `numero_clusters_otimo`.
9. KMeans final com esse `k` → `pickle.dump`.
10. **Descritor**: carregar modelo + scaler, desnormalizar centróides numéricos, reverter One-Hot da `regiao` (`.round(0).astype(int)` → `pd.from_dummies`).
11. **Inferência**: receber cliente novo, normalizar com `transform` (não `fit_transform`!), alinhar colunas com `reindex`, chamar `predict`.

Modelos de referência:
- Pipeline geral: [aula7praticadeclusters/cluster_housing.py](aula7praticadeclusters/cluster_housing.py)
- One-Hot na categórica: [aula6clusters/cluster_iris (2).py:42-46](aula6clusters/cluster_iris (2).py#L42-L46)
- Descritor com reversão One-Hot: [aula6clusters/descritor_cluster (1).py](aula6clusters/descritor_cluster (1).py)
- Inferência com alinhamento de colunas: [aula6clusters/iris_inferencia.py](aula6clusters/iris_inferencia.py)
- `reindex` para nova instância: [aula03/exercicio2_pandas.py:188-211](aula03/exercicio2_pandas.py#L188-L211)

---

# PARTE 5 — CHECKLIST FINAL ANTES DA PROVA

Antes de entrar na prova, garanta que sabe responder **sem consultar**:

- [ ] Fórmula do Min-Max e como reverter.
- [ ] Diferença entre `fit`, `transform`, `fit_transform`.
- [ ] Quando usar Label × One-Hot Encoding.
- [ ] Por que normalizar antes de clusterizar.
- [ ] Como ler CSV com `sep` e `decimal` corretos.
- [ ] Como salvar e carregar com `pickle` (`'wb'` × `'rb'`).
- [ ] Como funciona o método do cotovelo (versão visual e matemática).
- [ ] Como calcular a distorção com `cdist`.
- [ ] O que é `cluster_centers_`, `labels_`, `inertia_`.
- [ ] Como a inferência preserva a estrutura do treino (`reindex`, `concat + fillna`).
- [ ] O que muda do pipeline Iris para o Boston (separador, NA, ausência de categórica).
- [ ] Por que `random_state=42`.
- [ ] Pegadinha do `fit_transform` chamado depois de `fit` (re-treina!).
- [ ] Pegadinha do `pd.factorize` (ordem de aparição, não alfabética).
- [ ] Pegadinha do `pd.from_dummies` (precisa de inteiros).
