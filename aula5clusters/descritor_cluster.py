# ============================================================
# OBJETIVO DO SCRIPT
# ------------------------------------------------------------
# Este script LÊ o modelo de clusters já treinado (gerado pelo
# cluster_iris.py) e DESCREVE cada cluster, mostrando:
#   - os valores médios reais (desnormalizados) de cada atributo
#     no centroide;
#   - a classe predominante (Iris-setosa / versicolor / virginica)
#     de cada cluster, revertendo o one-hot encoding.
# ============================================================

#Imports
import pickle                # Para carregar (load) os arquivos .pkl salvos
import pandas as pd          # Para manipular os centroides em DataFrame

#Abrir o modelo de clusters
# 'rb' = read binary. pickle.load reconstrói o objeto KMeans
# exatamente como foi salvo (já treinado, com centroides etc.).
cluster_model = pickle.load(open('cluster_iris.pkl','rb'))

#Abrir o normalizador numérico salvo anteriormente
# Importante usar o MESMO normalizador do treino para conseguir
# DESNORMALIZAR (voltar à escala original em centímetros).
normalizador = pickle.load(open('normalizador_iris.pkl', 'rb'))

#Desnormalizar os centroides
# Lista com os nomes das colunas usadas durante o treino.
# A ORDEM aqui precisa bater com a ordem usada no cluster_iris.py:
# 4 atributos numéricos + 3 colunas one-hot da classe.
columns_names = ['sepal_length',
                 'sepal_width',
                 'petal_length',
                 'petal_width',
                 'Iris-setosa',
                 'Iris-versicolor',
                 'Iris-virginica']

#Converter os centroides em dataframe
# cluster_model.cluster_centers_ -> matriz numpy onde cada LINHA
# é um centroide e cada COLUNA é um atributo (na escala normalizada).
# Vira DataFrame para podermos selecionar colunas pelo nome.
dataframe = pd.DataFrame(cluster_model.cluster_centers_,
                          columns = columns_names
    )



# Selecionamos APENAS as colunas numéricas dos centroides e
# aplicamos inverse_transform: ele usa o min/max guardados no
# normalizador para "desfazer" a normalização e voltar aos valores
# reais (em cm). O resultado é convertido de volta para DataFrame
# com os mesmos nomes de coluna.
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
# print(pd.from_dummies(dataframe[['Iris-setosa',
#                  'Iris-versicolor',
#                  'Iris-virginica']]),
#                  sep='_')

# Os centroides têm valores fracionados nas colunas one-hot
# (ex.: 0.97, 0.03, 0.00). Para reverter o one-hot precisamos
# de valores 0 ou 1 -> .round(0).astype(int) arredonda e converte
# para inteiro. Depois pd.from_dummies recria a coluna 'class'
# original a partir das colunas binárias (faz o caminho inverso
# de get_dummies). O parâmetro sep='_' indica como os nomes foram
# separados durante o get_dummies.
class_dataframe = pd.from_dummies(dataframe[['Iris-setosa',
                 'Iris-versicolor',
                 'Iris-virginica']].round(0).astype(int),
                 sep='_')
# Renomeia a coluna resultante para 'class' (ficaria sem nome bonito)
class_dataframe.columns=['class']
# Mostra na tela qual classe predominou em cada cluster.
# Cada linha do print corresponde a um cluster (na ordem dos
# centroides). Útil para INTERPRETAR o que cada grupo representa.
print(class_dataframe)

