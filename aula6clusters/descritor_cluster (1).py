#Imports
import pickle                                       # pickle: para carregar os arquivos .pkl salvos no script de treino
import pandas as pd                                 # pandas: manipulação de DataFrames

#Abrir o modelo de clusters
# Carrega o modelo KMeans previamente treinado e salvo em 'cluster_iris.pkl'
# 'rb' = read binary (leitura em modo binário)
cluster_model = pickle.load(open('cluster_iris.pkl','rb'))

#Abrir o normalizador numérico salvo anteriormente
# Carrega o MinMaxScaler já ajustado, para conseguir desfazer a normalização (inverse_transform)
normalizador = pickle.load(open('normalizador_iris.pkl', 'rb'))

#Desnormalizar os centroides
# Define a ORDEM e os NOMES das colunas que correspondem ao formato dos centróides
# As 4 primeiras são numéricas, as 3 últimas são as colunas one-hot da classe
columns_names = ['sepal_length',
                 'sepal_width',
                 'petal_length',
                 'petal_width',
                 'Iris-setosa',
                 'Iris-versicolor',
                 'Iris-virginica']

#Converter os centroides em dataframe
# cluster_model.cluster_centers_ é uma matriz (n_clusters x n_atributos)
# Aqui essa matriz vira DataFrame para facilitar manipulação por nome de coluna
dataframe = pd.DataFrame(cluster_model.cluster_centers_,
                          columns = columns_names
    )



# Aplica a operação inversa do MinMaxScaler somente nas 4 colunas numéricas
# Isso devolve os valores ao intervalo original (cm de pétala/sépala) em vez de [0,1]
atributos_num_desnorm = pd.DataFrame(
    normalizador
      .inverse_transform(
          dataframe[
              ['sepal_length',
                 'sepal_width',
                 'petal_length',
                 'petal_width']]),
                 columns  = ['sepal_length',
                 'sepal_width',
                 'petal_length',
                 'petal_width']
                 )

#Desnormalizar as colunas codificadas com one_hot_encoder
# Os centróides têm valores médios (ex: 0.97, 0.02, 0.01) -> arredondamos para 0/1
# .round(0) arredonda para inteiro, .astype(int) garante o tipo int
class_dataframe = dataframe[['Iris-setosa',
                 'Iris-versicolor',
                 'Iris-virginica']].round(0).astype(int)

# pd.from_dummies faz o caminho inverso do get_dummies: junta as 3 colunas binárias em 1 coluna 'class'
class_dataframe = pd.from_dummies(class_dataframe)
class_dataframe.columns=['class']

#Juntar os dataframes: colunas numéricas desnormalizadas e a categoria desnormalizada
# Resultado final: descrição "humana" de cada cluster (medidas reais + classe predominante)
cluster = atributos_num_desnorm.join(class_dataframe)
print(cluster)


