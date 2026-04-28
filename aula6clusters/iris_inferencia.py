import pandas as pd                              # pandas: para criar DataFrames de entrada
import pickle                                    # pickle: para carregar os artefatos salvos (normalizador e modelo)

#Dados para criar os data frames
# Mesma estrutura de colunas usada no treinamento (4 numéricas + 3 one-hot da classe)
# É essencial que a entrada do .predict() tenha EXATAMENTE essa estrutura
columns_names = ['sepal_length',
                 'sepal_width',
                 'petal_length',
                 'petal_width',
                 'Iris-setosa',
                 'Iris-versicolor',
                 'Iris-virginica']

#Criar um dataframe vazio, com a estrututura desejada
# DataFrame "molde": serve só para garantir que existam todas as colunas no formato correto
flor_dataframe= pd.DataFrame(columns = columns_names)

#nova flor
# Lista de listas (matriz 1x4) com as 4 medidas de uma nova flor a ser classificada
nova_flor = [[6.4, 2.8, 5.6, 2.1]] #Medidas da pétala e do cálice

#abrir o normalizador
# Carrega o MinMaxScaler já ajustado no treinamento (mesma escala dos dados originais)
normalizador = pickle.load(open('normalizador_iris.pkl', 'rb'))
#abrir o modelo salvo
# Carrega o modelo KMeans treinado para fazer a predição do cluster
cluster_iris = pickle.load(open('cluster_iris.pkl', 'rb'))

#Normalizar os dados de entrada
# .transform aplica a mesma normalização do treino aos novos dados (NÃO usar fit_transform aqui!)
nova_flor_norm = normalizador.transform(nova_flor)

#converter a nova instancia normalizada em dataframe
# Vira DataFrame com os nomes das 4 colunas numéricas
nova_flor_norm = pd.DataFrame(nova_flor_norm,
                              columns =   ['sepal_length',
                                            'sepal_width',
                                            'petal_length',
                                            'petal_width'])
#Concatenar o dataframe da nova instancia com o dataframe vazio (que possui o formato final do objeto)
# pd.concat empilha os DataFrames; .fillna(0) preenche as 3 colunas one-hot ausentes com 0
# Resultado: DataFrame com as 7 colunas esperadas pelo modelo
flor_nova_instancia = pd.concat([nova_flor_norm, flor_dataframe]).fillna(0)
# print(flor_nova_instancia)
# .predict() retorna o número do cluster (0, 1, 2, ...) ao qual a nova flor pertence
cluster_flor = cluster_iris.predict(flor_nova_instancia)
print('Cluster da nova flor:', cluster_flor)
