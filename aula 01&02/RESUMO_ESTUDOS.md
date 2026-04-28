# Resumo de Estudos — Aula 01 & 02

## Tema central: Pré-Processamento de Dados em Machine Learning

> "Garbage In, Garbage Out" — a qualidade dos dados define o limite superior do que o modelo consegue aprender.

---

## 1. Conceitos Teóricos (slides do `Pre_Processamento_Machine_Learning.pptx`)

### 1.1 Por que pré-processar?
- Algoritmos de ML **só entendem números**. Tudo que não é número precisa ser convertido.
- Dados em escalas muito diferentes (ex.: idade 0–100 vs. salário 1.000–100.000) fazem o modelo dar mais peso à variável de maior magnitude, mesmo que ela não seja a mais importante.

### 1.2 Tipos de dados

**Escalares (numéricos)** — representam quantidades com significado matemático.

| Subtipo | Definição | Exemplo |
|---|---|---|
| Discretas | Valores específicos e contáveis (geralmente inteiros) | Nº de filhos {0, 1, 2, ...} |
| Contínuas | Qualquer valor dentro de um intervalo, com precisão teoricamente infinita | Altura {1,65; 1,67; 1,73; ...} |

**Categóricos** — representam rótulos/categorias.

| Subtipo | Definição | Exemplo |
|---|---|---|
| Nominais | Categorias **sem ordem** natural | Estado civil {solteiro, casado, divorciado} |
| Ordinais | Categorias **com ordem** natural, mas intervalos não necessariamente iguais | Nível escolar {fundamental, médio, superior, pós} |

> Cuidado: CEP **parece** número mas é categórico (não faz sentido somar/calcular média de CEP).

---

### 1.3 Min-Max Scaler (normalização)

Transforma os valores para uma escala fixa, geralmente **[0, 1]**.

**Fórmula:**

```
X_norm = (X - X_min) / (X_max - X_min)
```

**Exemplo do slide:** salários `[1500, 3000, 5500, 10000]`
- `X_min = 1500`, `X_max = 10000`
- Para `5500` → `(5500 - 1500) / (10000 - 1500) ≈ 0,47`

**Cuidados importantes:**
- **Sensível a outliers**: um único valor anômalo "espreme" todos os outros perto de zero.
- **Evitar data leakage**: o `fit` (cálculo de min/max) deve usar **apenas o conjunto de treino**, e depois apenas `transform` é aplicado no teste. Caso contrário, informação do teste "vaza" para o treino.

---

### 1.4 Codificação de variáveis categóricas

**Erro comum:** atribuir números arbitrários (ex.: vermelho=1, verde=2, azul=3) cria uma **ordem inexistente** que o modelo vai interpretar como hierarquia.

| Técnica | Como funciona | Quando usar |
|---|---|---|
| **Label Encoding** | Atribui um inteiro por categoria (uma só coluna) | Variáveis **ordinais** (ordem faz sentido) |
| **One-Hot Encoding** | Cria **uma coluna binária por categoria** | Variáveis **nominais** (sem ordem) |

**Exemplo One-Hot para Gênero:**

| Original | Gênero_F | Gênero_M |
|---|---|---|
| F | 1 | 0 |
| M | 0 | 1 |

---

## 2. Código: [normalizacao.py](normalizacao.py)

Treina e salva um normalizador Min-Max em disco (para reutilizar depois).

```python
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import pickle

# 1) Dados de exemplo (4 amostras, 1 atributo cada)
dados = np.array([
    [1500], [3000], [5500], [10000]
])

# 2) Instancia o normalizador (por padrão escala para [0, 1])
scaler = MinMaxScaler()

# 3) fit() = APRENDE min e max a partir dos dados
scaler_model = scaler.fit(dados)

# 4) Salva o modelo treinado em arquivo .pkl (serialização com pickle)
#    Assim podemos usar o MESMO min/max em novos dados depois,
#    sem precisar recalcular (evita data leakage).
pickle.dump(scaler_model, open('scaler1.pkl', 'wb'))

# 5) Aplica a normalização nos dados originais
#    OBS DO PROFESSOR: aqui está usando fit_transform, mas como
#    o scaler já foi treinado no passo 3, o ideal seria usar
#    apenas transform(dados) — fit_transform "re-treina" o modelo.
dados_norm = scaler_model.fit_transform(dados)

print(dados)       # [[1500] [3000] [5500] [10000]]
print(dados_norm)  # [[0.] [0.176...] [0.470...] [1.]]
```

**Pontos-chave para a prova:**
- `fit()` → calcula parâmetros (min, max).
- `transform()` → aplica a transformação usando os parâmetros já calculados.
- `fit_transform()` → faz os dois de uma vez (use só no treino).
- `pickle.dump` salva objetos Python em arquivo (modo `'wb'` = write binary).

---

## 3. Código: [normalizar_nova_instancia.py](normalizar_nova_instancia.py)

Carrega o modelo salvo e normaliza um novo dado, mostrando também como **reverter** a normalização.

```python
import pickle

# 1) Carrega o normalizador previamente treinado
#    'rb' = read binary
scaler_model = pickle.load(open('scaler1.pkl', 'rb'))

# 2) Novo dado a ser normalizado
#    PRECISA estar em formato 2D (lista de listas), porque
#    o scikit-learn espera formato (n_amostras, n_features).
novo_dado = [[2000]]

# 3) Aplica a normalização usando o min/max ORIGINAL (do treino)
#    -> NÃO chamamos fit() de novo, apenas transform()
novo_dado_norm = scaler_model.transform(novo_dado)

print(novo_dado)        # [[2000]]
print(novo_dado_norm)   # [[0.0588...]]  -> (2000-1500)/(10000-1500)

# 4) inverse_transform faz o caminho contrário:
#    pega valor normalizado e devolve a escala original
dado_revertido = scaler_model.inverse_transform(novo_dado_norm)
print(dado_revertido)   # [[2000.]]
```

**Por que isso é importante?**
Em produção, o modelo é treinado **uma vez** e depois usado para prever dados novos que chegam um a um. Esses dados precisam ser normalizados com os **mesmos parâmetros** do treino — por isso salvamos o scaler.

---

## 4. Dataset: [dados_normalizar.csv](dados_normalizar.csv)

200 linhas com 4 colunas, separadas por **`;`** (e vírgula como separador decimal — padrão brasileiro).

| Coluna | Tipo | Observação |
|---|---|---|
| `idade` | Numérica discreta (inteiro) | 1 a 100 |
| `altura` | Numérica contínua (float) | em metros, ex: `1,75` |
| `Peso` | Numérica discreta/contínua | em kg |
| `sexo` | Categórica nominal | `F` ou `M` — precisa de One-Hot |

**Como ler em Python (cuidado com o separador):**
```python
import pandas as pd
df = pd.read_csv('dados_normalizar.csv', sep=';', decimal=',')
```

**O que provavelmente será pedido como exercício:**
1. Aplicar `MinMaxScaler` nas colunas numéricas (`idade`, `altura`, `Peso`).
2. Aplicar `OneHotEncoder` (ou `pd.get_dummies`) na coluna `sexo`.
3. Salvar os modelos com `pickle` para reuso.

---

## 5. Checklist mental para pré-processar qualquer dataset

1. **Identificar o tipo de cada coluna** (escalar discreta/contínua, categórica nominal/ordinal).
2. **Tratar valores faltantes** (não coberto nesta aula, mas vem nas próximas).
3. **Codificar categóricas:**
   - Nominal → One-Hot.
   - Ordinal → Label Encoding (com ordem manual, se necessário).
4. **Normalizar/padronizar numéricas** (Min-Max ou StandardScaler).
5. **Sempre `fit` no treino** e só `transform` no teste/produção.
6. **Salvar os modelos de pré-processamento** (pickle) junto com o modelo final.

---

## 6. Referências bibliográficas (do slide final)

- FACELI, Katti et al. *Inteligência Artificial: Uma Abordagem de Aprendizado de Máquina*. LTC, 2021.
- GÉRON, Aurélien. *Mãos à Obra: Aprendizado de Máquina com Scikit-Learn & TensorFlow*. Alta Books, 2019.
- HASTIE, T.; TIBSHIRANI, R.; FRIEDMAN, J. *The Elements of Statistical Learning*. Springer, 2009.
- MCKINNEY, Wes. *Python para Análise de Dados*. Novatec, 2018.
