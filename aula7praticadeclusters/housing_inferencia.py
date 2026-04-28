# SISTEMAS INTELIGENTES AVANÇADOS
# Inferência — Boston Housing
# Objetivo: dado um imóvel desconhecido (com seus 14 atributos),
# dizer a qual cluster aprendido no treino ele pertence.

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import pandas as pd                              # pandas: para criar DataFrames de entrada
import pickle                                    # pickle: carregar normalizador e modelo salvos

# ----------------------------------------------------------------------
# 1. Estrutura das colunas
# ----------------------------------------------------------------------
# É ESSENCIAL que a entrada do .predict() tenha exatamente a mesma estrutura usada no treino,
# na mesma ORDEM e com os mesmos NOMES. Caso contrário o KMeans erra a predição.
columns_names = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
    'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'MEDV'
]

# ----------------------------------------------------------------------
# 2. Definir o(s) imóvel(eis) novo(s) para classificar
# ----------------------------------------------------------------------
# Lista de listas: cada lista interna é UM imóvel com seus 14 valores na ORDEM acima.
# Aqui usamos um exemplo plausível baseado no próprio dataset.
# Para classificar vários imóveis de uma vez, basta adicionar mais listas.
novo_imovel = [[
    0.05,    # CRIM
    18.0,    # ZN
    2.31,    # INDUS
    0,       # CHAS
    0.538,   # NOX
    6.5,     # RM
    65.0,    # AGE
    4.09,    # DIS
    1,       # RAD
    296,     # TAX
    15.3,    # PTRATIO
    396.9,   # B
    5.0,     # LSTAT
    24.0     # MEDV
]]

# ----------------------------------------------------------------------
# 3. Abrir o normalizador e o modelo salvos
# ----------------------------------------------------------------------
# Carrega o MinMaxScaler já ajustado no treinamento (mesma escala dos dados originais).
normalizador = pickle.load(open('normalizador_housing.pkl', 'rb'))

# Carrega o KMeans treinado para fazer a predição.
cluster_housing = pickle.load(open('cluster_housing.pkl', 'rb'))

# ----------------------------------------------------------------------
# 4. Normalizar os dados de entrada
# ----------------------------------------------------------------------
# Importante: usamos .transform() e NÃO .fit_transform(), porque:
#   - fit_transform reaprenderia o min/max só dos dados novos (1 amostra → min=max → divisão por zero
#     ou normalização sem sentido).
#   - O correto é reaproveitar os parâmetros aprendidos no treino, salvos no .pkl.
novo_imovel_norm = normalizador.transform(novo_imovel)

# Converte o array NumPy normalizado de volta para DataFrame com as colunas certas.
# O KMeans aceita array, mas o DataFrame é mais legível e evita warnings sobre nomes de features.
novo_imovel_norm = pd.DataFrame(
    novo_imovel_norm,
    columns=columns_names
)

# ----------------------------------------------------------------------
# 5. Predizer o cluster
# ----------------------------------------------------------------------
# .predict() devolve um array com o índice do cluster (0, 1, 2, ...) para CADA linha de entrada.
cluster_imovel = cluster_housing.predict(novo_imovel_norm)
print('Cluster do(s) novo(s) imóvel(eis):', cluster_imovel)
