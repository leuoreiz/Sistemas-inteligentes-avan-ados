#SISTEMAS INTELITGENTES
#Modelos não supervisionados
#Base iris

# ============================================================
# OBJETIVO DO SCRIPT
# ------------------------------------------------------------
# Este script realiza um agrupamento (clustering) na base Iris
# usando o algoritmo K-Means. Como é um modelo NÃO SUPERVISIONADO,
# o algoritmo descobre grupos sozinho, sem usar a coluna 'class'
# como rótulo de treino (a coluna é incluída só para descrever
# os grupos depois).
# ============================================================

#Imports
import pandas as pd                                   # Manipulação de dados em DataFrames
from sklearn.preprocessing import MinMaxScaler        # Normaliza valores numéricos para o intervalo [0, 1]
import pickle                                         # Serializa (salva) objetos Python em arquivo binário

#1. Abrir os dados
# read_csv lê o arquivo CSV. O parâmetro sep=';' indica que o
# separador das colunas é ponto-e-vírgula (e não vírgula).
dados = pd.read_csv('iris.csv', sep= ';')

#2. Normalizar os dados
#2.1 Separar atributos numéricos e atributos categóricos
# drop(columns=['class']) -> remove a coluna 'class' e devolve
# só os atributos numéricos (sepal_length, sepal_width, etc.)
dados_num = dados.drop(columns=['class'])
# Aqui guardamos APENAS a coluna 'class' (categoria de cada flor)
dados_cat = dados['class']

#2.2 Normalizar os dados numéricos
# -- Instanciar o normalizador
# MinMaxScaler escala cada coluna usando: (x - min) / (max - min)
# Resultado: todos os valores ficam entre 0 e 1.
scaler = MinMaxScaler()
# -- Treinar o normalizador
# .fit() calcula os valores de min e max de cada coluna,
# mas ainda NÃO transforma os dados.
normalizador = scaler.fit(dados_num)
# -- Salvar o normalizador para uso posterior
# pickle.dump grava o objeto 'normalizador' em disco no modo 'wb'
# (write binary). Isso permite reusar exatamente o mesmo min/max
# depois (no descritor_cluster.py) para reverter a normalização.
pickle.dump(
            normalizador,
            open(
                'normalizador_iris.pkl', 'wb'
                ))
# -- normalizar os dados
# fit_transform faz fit() + transform() ao mesmo tempo, devolvendo
# uma matriz numpy com os valores já normalizados entre 0 e 1.
dados_num_norm = normalizador.fit_transform(dados_num)

#2.3 Normalizar os dados categóricos
# get_dummies aplica One-Hot Encoding: transforma a coluna 'class'
# em três colunas binárias (Iris-setosa, Iris-versicolor, Iris-virginica),
# colocando 1 na coluna correspondente à classe da linha.
# dtype=int força os valores a serem 0/1 inteiros (em vez de True/False).
dados_cat_norm = pd.get_dummies(
                    dados_cat, prefix_sep='_',
                    dtype=int)

#2.4 Reagrupas os objetos normalizados em um data frame
#---- Converter a matriz numérica (dados_num_norm) em dataframe
# fit_transform devolveu um numpy array (sem nomes de coluna).
# Aqui voltamos a transformar em DataFrame mantendo os nomes
# originais das colunas numéricas.
dados_num_norm = pd.DataFrame(dados_num_norm,
                              columns = dados_num.columns)

# --  juntar o dados_num_norm com o dados_cat_norm
# .join() concatena lado a lado os atributos numéricos normalizados
# com as colunas one-hot da classe. Resultado: um único DataFrame
# pronto para treinar o KMeans.
dados_norm = dados_num_norm.join(dados_cat_norm)
# print(dados_norm.columns)

#3. HIPERPARAMETRIZAR
#Vamos determinar o número ótimo de clusters antes do treinamento
from sklearn.cluster import KMeans #Kmeans é um clusterizador
import math
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist #método para cálculo de distâncias cartesianas
import numpy as np
distortions=[] #Matriz para armazenar as distorçoes
# K será o conjunto de quantidades de clusters testadas: 1, 2, 3, ...
# até o número de linhas do dataset. Para cada K vamos treinar um KMeans.
K = range(1, dados.shape[0])
for i in K:
    # Instancia e treina um KMeans com 'i' clusters.
    # random_state=42 fixa a aleatoriedade para que o resultado
    # seja reprodutível (mesmo resultado em cada execução).
    cluster_model = KMeans(n_clusters=i,
                           random_state=42).fit(dados_norm)

    #calcular e armazenar a distorção de cada treinamento
    # cdist calcula a distância euclidiana de cada ponto do dataset
    # até cada centroide, retornando uma matriz (n_pontos x i_centroides).
    # np.min(..., axis=1) -> pega, para cada ponto, a menor distância
    #                       (distância até o centroide MAIS PRÓXIMO).
    # Divide pelo total de pontos -> média das menores distâncias.
    # sum(...) -> soma final, que representa a "distorção" daquele K.
    # Quanto menor a distorção, mais "compactos" estão os clusters.
    distortions.append(
        sum(
            np.min(
                cdist(dados_norm,
                      cluster_model.cluster_centers_,
                      'euclidean'), axis=1)/dados_norm.shape[0]
            )
        )

#cria o gráfico para ilustar com a matriz distortions x K
# Bloco comentado: serviria para visualizar a curva do "cotovelo"
# (Elbow Method). Eixo X = nº de clusters, Eixo Y = distorção.
# fig, ax = plt.subplots()
# ax.plot(K, distortions)
# ax.set(xlabel='n Clusters', ylabel='Distorcoes')
# ax.grid()
# plt.show()

#Determinar o número ótimo de cluster para o modelo
# ------------------------------------------------------------
# Aqui usamos o "método da maior distância à reta" para achar
# automaticamente o cotovelo (elbow). A ideia:
# 1) Traça-se uma reta entre o primeiro ponto (x0, y0) e o último
#    ponto (xn, yn) da curva de distorções.
# 2) Para cada ponto i da curva, calcula-se a distância
#    perpendicular dele até essa reta.
# 3) O ponto com a MAIOR distância é o "cotovelo" -> o K ótimo.
# Fórmula usada: distância de um ponto (x,y) a uma reta passando
# por (x0,y0) e (xn,yn):
#     |(yn-y0)*x - (xn-x0)*y + xn*y0 - yn*x0| / sqrt((yn-y0)^2 + (xn-x0)^2)
# ------------------------------------------------------------
x0 = K[0]                  # primeiro K (1)
y0 = distortions[0]        # distorção correspondente ao primeiro K
xn = K[-1]                 # último K
yn = distortions[-1]       # distorção correspondente ao último K
distances = []
for i in range(len(distortions)):
    x = K[i]
    y = distortions[i]
    # Numerador: parte de cima da fórmula (com módulo absoluto)
    numerador = abs(
        (yn-y0)*x - (xn-x0)*y + xn*y0 - yn*x0
    )
    # Denominador: comprimento da reta (norma)
    denominador = math.sqrt(
        (yn-y0)**2 + (xn-x0)**2
    )
    distances.append(numerador/denominador)

# np.max(distances) -> maior distância encontrada
# .index(...) -> posição dessa maior distância na lista
# K[...] -> número de clusters correspondente a essa posição
numero_clusters_otimo = K[distances.index(np.max(distances))]

#Treinar o modelo com o número ótimo
# Agora que sabemos o melhor K, treinamos o KMeans definitivo.
cluster_model = KMeans(
                        n_clusters= numero_clusters_otimo,
                        random_state= 42).fit(dados_norm)

#Salvar o modelo para uso posterior
# Grava o modelo treinado em disco para ser carregado depois
# pelo descritor_cluster.py (que vai interpretar os centroides).
pickle.dump(cluster_model, open('cluster_iris.pkl', 'wb'))

