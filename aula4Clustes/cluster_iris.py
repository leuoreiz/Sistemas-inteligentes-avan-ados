#SISTEMAS INTELITGENTES
#Modelos não supervisionados
#Base iris

# =============================================================================
# OBJETIVO GERAL DO SCRIPT:
# Aplicar um modelo de aprendizado NÃO SUPERVISIONADO (clusterização K-Means)
# sobre a base de dados Iris. Antes de treinar o modelo, os dados precisam ser
# pré-processados (normalizados) e o número ótimo de clusters precisa ser
# determinado (hiperparametrização via método do cotovelo / elbow method).
# =============================================================================

#Imports
import pandas as pd                              # pandas: manipulação de dados em DataFrames (tabelas)
from sklearn.preprocessing import MinMaxScaler   # MinMaxScaler: normaliza valores numéricos para o intervalo [0, 1]
import pickle                                    # pickle: serializa (salva em disco) objetos Python para reuso futuro

#1. Abrir os dados
# Lê o arquivo CSV. O parâmetro sep=';' indica que as colunas estão separadas
# por ponto-e-vírgula (e não por vírgula, que é o padrão).
# O resultado é um DataFrame com as colunas: sepal_length, sepal_width,
# petal_length, petal_width e class.
dados = pd.read_csv('iris.csv', sep= ';')

#2. Normalizar os dados
#2.1 Separar atributos numéricos e atributos categóricos
# Como a normalização numérica e a categórica são diferentes, precisamos
# separar as colunas. drop(columns=['class']) remove a coluna 'class' e
# devolve apenas os atributos numéricos.
dados_num = dados.drop(columns=['class'])
# Aqui isolamos somente a coluna categórica 'class' (espécie da flor).
dados_cat = dados['class']

#2.2 Normalizar os dados numéricos
# -- Instanciar o normalizador
# Cria um objeto MinMaxScaler. Por padrão, ele normaliza para o intervalo [0, 1]
# usando a fórmula: x_norm = (x - min) / (max - min).
scaler = MinMaxScaler()
# -- Treinar o normalizador
# .fit() calcula o mínimo e o máximo de cada coluna (aprende os parâmetros),
# mas ainda NÃO transforma os dados. Devolve o próprio objeto treinado.
normalizador = scaler.fit(dados_num)
# -- Salvar o normalizador para uso posterior
# pickle.dump salva o objeto em um arquivo binário ('wb' = write binary).
# Isso permite reusar exatamente o mesmo normalizador em produção,
# sem precisar treinar de novo (ex.: ao receber dados novos para prever).
pickle.dump(
            normalizador,
            open(
                'normalizador_iris.pkl', 'wb'
                ))
# -- normalizar os dados
# .fit_transform() faz duas coisas: treina (fit) e aplica a normalização (transform)
# devolvendo uma matriz numpy (numérica pura, sem nomes de colunas).
# OBS DIDÁTICA: como já fizemos .fit() acima, aqui o ideal seria apenas
# .transform(dados_num). Usar fit_transform de novo refit-treina o scaler.
dados_num_norm = normalizador.fit_transform(dados_num)

#2.3 Normalizar os dados categóricos
# get_dummies aplica One-Hot Encoding: transforma cada categoria em uma
# coluna binária (0/1). Ex.: 'Iris-setosa' vira a coluna class_Iris-setosa.
# - prefix_sep='_': separador entre o nome da coluna original e o valor.
# - dtype=int: força o resultado a ser 0/1 inteiros (em vez de True/False).
dados_cat_norm = pd.get_dummies(
                    dados_cat, prefix_sep='_',
                    dtype=int)

#2.4 Reagrupas os objetos normalizados em um data frame
#---- Converter a matriz numérica (dados_num_norm) em dataframe
# fit_transform devolveu uma matriz numpy (sem cabeçalho). Aqui reconstruímos
# o DataFrame reaproveitando os nomes originais das colunas numéricas.
dados_num_norm = pd.DataFrame(dados_num_norm,
                              columns = dados_num.columns)

# --  juntar o dados_num_norm com o dados_cat_norm
# .join() concatena dois DataFrames lado a lado (alinhando pelo índice).
# Resultado final: tabela com atributos numéricos normalizados + colunas
# binárias do One-Hot Encoding da classe.
dados_norm = dados_num_norm.join(dados_cat_norm)

#3. HIPERPARAMETRIZAR
#Vamos determinar o número ótimo de clusters antes do treinamento
from sklearn.cluster import KMeans                 # KMeans: algoritmo de clusterização baseado em centróides
import math                                         # math: funções matemáticas básicas (sqrt, log, etc.)
import matplotlib.pyplot as plt                     # matplotlib: biblioteca para gerar gráficos
from scipy.spatial.distance import cdist            # cdist: calcula distâncias entre conjuntos de pontos
import numpy as np                                  # numpy: arrays e operações matemáticas vetorizadas

# Lista que vai guardar o valor da "distorção" (inércia) para cada valor de k
# testado. A distorção mede o quão compactos os clusters estão.
distortions=[] #Matriz para armazenar as distorçoes

# range(1, dados.shape[0]) cria os valores de k que serão testados:
# de 1 até o número total de amostras - 1.
# dados.shape devolve (linhas, colunas); dados.shape[0] = nº de linhas.
# OBS: na prática, varremos um intervalo bem menor (ex.: 1 a 10) — varrer
# todos os k até N é caro e desnecessário.
K = range(1, dados.shape[0])

# Loop para treinar um KMeans para cada k em K.
for i in K:
    # Instancia e treina o KMeans com i clusters.
    # - n_clusters=i: quantos grupos formar.
    # - random_state=42: fixa a semente aleatória para reprodutibilidade
    #   (a inicialização dos centróides é aleatória; com random_state fixo,
    #   o resultado é sempre o mesmo).
    # .fit(dados_norm): treina sobre a tabela normalizada (numérica + dummies).
    cluster_model = KMeans(n_clusters=i,
                           random_state=42).fit(dados_norm)

#Paramos aqui. Falta calcular a distorcao para cada iteração
#continuaremos na aula do dia 31/03
