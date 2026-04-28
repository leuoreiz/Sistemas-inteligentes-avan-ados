#SISTEMAS INTELITGENTES
#Modelos não supervisionados
#Base iris

#Imports
import pandas as pd                                   # pandas: manipulação de dados em forma de tabela (DataFrame)
from sklearn.preprocessing import MinMaxScaler        # MinMaxScaler: normaliza valores numéricos para o intervalo [0, 1]
import pickle                                         # pickle: serializa objetos Python (salva/carrega modelos em disco)

#1. Abrir os dados
# Lê o arquivo CSV usando ';' como separador e armazena num DataFrame chamado 'dados'
dados = pd.read_csv('iris.csv', sep= ';')

#2. Normalizar os dados
#2.1 Separar atributos numéricos e atributos categóricos
# Remove a coluna 'class' (categórica) e mantém só as 4 medidas numéricas (sepal_length, sepal_width, petal_length, petal_width)
dados_num = dados.drop(columns=['class'])
# Guarda separadamente a coluna 'class' que contém o tipo da flor (Iris-setosa, Iris-versicolor, Iris-virginica)
dados_cat = dados['class']

#2.2 Normalizar os dados numéricos
# -- Instanciar o normalizador
# Cria o objeto MinMaxScaler (ainda não treinado, só configurado)
scaler = MinMaxScaler()
# -- Treinar o normalizador
# .fit() aprende os valores mínimo e máximo de cada coluna numérica
normalizador = scaler.fit(dados_num)
# -- Salvar o normalizador para uso posterior
# pickle.dump grava o objeto 'normalizador' em um arquivo binário (.pkl) para reutilizar depois
# 'wb' = write binary (escrita em modo binário)
pickle.dump(
            normalizador,
            open(
                'normalizador_iris.pkl', 'wb'
                ))
# -- normalizar os dados
# Aplica a normalização: transforma cada valor para o intervalo [0,1] segundo o min/max aprendido
# Obs: aqui usa fit_transform, mas como já foi treinado acima, bastaria .transform()
dados_num_norm = normalizador.fit_transform(dados_num)

#2.3 Normalizar os dados categóricos
# Aplica One-Hot Encoding: transforma a coluna 'class' em 3 colunas binárias (uma por categoria)
# prefix_sep='_' define o separador no nome das novas colunas; dtype=int garante 0/1 inteiros
dados_cat_norm = pd.get_dummies(
                    dados_cat, prefix_sep='_',
                    dtype=int)

#2.4 Reagrupas os objetos normalizados em um data frame
#---- Converter a matriz numérica (dados_num_norm) em dataframe
# fit_transform devolve um array numpy; aqui voltamos para DataFrame com os nomes originais das colunas
dados_num_norm = pd.DataFrame(dados_num_norm,
                              columns = dados_num.columns)

# --  juntar o dados_num_norm com o dados_cat_norm
# .join() une as colunas numéricas normalizadas com as colunas binárias da classe
dados_norm = dados_num_norm.join(dados_cat_norm)
# print(dados_norm.columns)

#3. HIPERPARAMETRIZAR
#Vamos determinar o número ótimo de clusters antes do treinamento
from sklearn.cluster import KMeans #Kmeans é um clusterizador
import math                                            # math: funções matemáticas (sqrt, etc.)
import matplotlib.pyplot as plt                        # matplotlib: criação de gráficos
from scipy.spatial.distance import cdist #método para cálculo de distâncias cartesianas
import numpy as np                                     # numpy: operações vetoriais/matriciais
distortions=[] #Matriz para armazenar as distorçoes
# Define a faixa de valores de K (número de clusters) a testar: de 1 até o total de instâncias
K = range(1, dados.shape[0])
# Loop que treina um KMeans para cada valor de K e mede a "distorção" (qualidade do agrupamento)
for i in K:
    # Cria e treina o KMeans com i clusters; random_state=42 garante reprodutibilidade
    cluster_model = KMeans(n_clusters=i,
                           random_state=42).fit(dados_norm)

    #calcular e armazenar a distorção de cada treinamento
    # cdist calcula a distância euclidiana entre cada ponto e cada centróide
    # np.min(..., axis=1) pega a menor distância (distância ao centróide mais próximo)
    # divide pela quantidade de pontos e soma -> média das distâncias mínimas (distorção)
    distortions.append(
        sum(
            np.min(
                cdist(dados_norm,
                      cluster_model.cluster_centers_,
                      'euclidean'), axis=1)/dados_norm.shape[0]
            )
        )

#cria o gráfico para ilustar com a matriz distortions x K
# Bloco comentado: serviria para visualizar o "método do cotovelo" (Elbow Method)
# fig, ax = plt.subplots()
# ax.plot(K, distortions)
# ax.set(xlabel='n Clusters', ylabel='Distorcoes')
# ax.grid()
# plt.show()

#Determinar o número ótimo de cluster para o modelo
# Em vez de escolher o "cotovelo" visualmente, usa-se a fórmula da distância de um ponto à reta
# A reta vai do primeiro ponto (x0, y0) ao último (xn, yn) da curva de distorções
# O K ótimo é aquele cujo ponto da curva está MAIS DISTANTE dessa reta (cotovelo matemático)
x0 = K[0]
y0 = distortions[0]
xn = K[-1]
yn = distortions[-1]
distances = []
for i in range(len(distortions)):
    x = K[i]
    y = distortions[i]
    # Numerador: módulo da equação da reta aplicada ao ponto (x, y)
    numerador = abs(
        (yn-y0)*x - (xn-x0)*y + xn*y0 - yn*x0
    )
    # Denominador: comprimento do vetor diretor da reta
    denominador = math.sqrt(
        (yn-y0)**2 + (xn-x0)**2
    )
    # Distância perpendicular do ponto (x, y) à reta inicial-final
    distances.append(numerador/denominador)

# O número ótimo de clusters corresponde ao K com maior distância (cotovelo)
numero_clusters_otimo = K[distances.index(np.max(distances))]

#Treinar o modelo com o número ótimo
# Cria o KMeans definitivo já com o melhor K encontrado e ajusta aos dados normalizados
cluster_model = KMeans(
                        n_clusters= numero_clusters_otimo,
                        random_state= 42).fit(dados_norm)

#Salvar o modelo para uso posterior
# Serializa o modelo treinado em 'cluster_iris.pkl' para ser carregado em outros scripts
pickle.dump(cluster_model, open('cluster_iris.pkl', 'wb'))

