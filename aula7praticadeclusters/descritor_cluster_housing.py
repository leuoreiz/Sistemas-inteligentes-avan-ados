# SISTEMAS INTELIGENTES AVANÇADOS
# Descritor de clusters — Boston Housing
# Objetivo: olhar para os centróides aprendidos pelo KMeans e descrevê-los em
# valores "humanos" (desnormalizados), para que cada cluster vire um perfil de imóvel.

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import pickle                                       # pickle: para carregar os artefatos salvos no treino
import pandas as pd                                 # pandas: manipulação de DataFrames

# ----------------------------------------------------------------------
# 1. Abrir o modelo de clusters
# ----------------------------------------------------------------------
# Carrega o KMeans previamente treinado e salvo em 'cluster_housing.pkl'.
# 'rb' = read binary (leitura em modo binário).
cluster_model = pickle.load(open('cluster_housing.pkl', 'rb'))

# ----------------------------------------------------------------------
# 2. Abrir o normalizador numérico salvo anteriormente
# ----------------------------------------------------------------------
# Carrega o MinMaxScaler já ajustado (com o min/max do treino), para conseguir
# desfazer a normalização (inverse_transform).
normalizador = pickle.load(open('normalizador_housing.pkl', 'rb'))

# ----------------------------------------------------------------------
# 3. Definir os nomes/ordem das colunas dos centróides
# ----------------------------------------------------------------------
# A ordem PRECISA ser exatamente a mesma usada no treino, senão a desnormalização
# aplica o min/max errado em cada coluna.
columns_names = [
    'CRIM',     # taxa de criminalidade per capita por cidade
    'ZN',       # proporção de terrenos residenciais com lotes > 25 mil sq.ft
    'INDUS',    # proporção de hectares comerciais não-varejo
    'CHAS',     # variável dummy do Rio Charles (1 se faz divisa, 0 caso contrário)
    'NOX',      # concentração de óxido nítrico (poluição)
    'RM',       # média de quartos por imóvel
    'AGE',      # proporção de unidades construídas antes de 1940
    'DIS',      # distância (ponderada) a 5 centros de emprego de Boston
    'RAD',      # índice de acessibilidade a rodovias radiais
    'TAX',      # imposto territorial por US$ 10.000
    'PTRATIO',  # razão aluno-professor por cidade
    'B',        # 1000(Bk - 0.63)^2 — proporção de população negra por cidade
    'LSTAT',    # % de população de baixa renda
    'MEDV'      # valor mediano dos imóveis (em US$ 1.000) — TARGET no Kaggle
]

# ----------------------------------------------------------------------
# 4. Converter os centróides em DataFrame
# ----------------------------------------------------------------------
# cluster_model.cluster_centers_ é uma matriz (n_clusters x n_atributos).
# Vira DataFrame só para manipular por NOME de coluna (mais legível).
dataframe = pd.DataFrame(
    cluster_model.cluster_centers_,
    columns=columns_names
)

# ----------------------------------------------------------------------
# 5. Desnormalizar TODAS as colunas (todas são numéricas neste dataset)
# ----------------------------------------------------------------------
# inverse_transform aplica a operação inversa do MinMaxScaler:
#   x = x_norm * (max - min) + min
# Devolve os valores na escala original (taxa de criminalidade real, nº médio de quartos, etc.).
# Como aqui não usamos one-hot encoding, basta desnormalizar tudo de uma vez.
atributos_desnorm = pd.DataFrame(
    normalizador.inverse_transform(dataframe[columns_names]),
    columns=columns_names
)

# ----------------------------------------------------------------------
# 6. Mostrar a descrição dos clusters
# ----------------------------------------------------------------------
# Cada LINHA do print abaixo é um perfil de imóvel típico daquele cluster.
# Ex.: cluster com NOX baixo, RM alto, MEDV alto → bairro nobre/limpo.
#       cluster com CRIM alto, LSTAT alto, MEDV baixo → região mais carente.
cluster = atributos_desnorm
print('Descrição dos clusters (centróides desnormalizados):')
print(cluster.round(3))

# Quantos imóveis caíram em cada cluster (tamanho do segmento)
# .labels_ é um vetor com o cluster atribuído a cada ponto do treino.
import numpy as np
labels, counts = np.unique(cluster_model.labels_, return_counts=True)
print('\nTamanho de cada cluster (nº de imóveis):')
for lab, c in zip(labels, counts):
    print(f'  Cluster {lab}: {c} imóveis')
