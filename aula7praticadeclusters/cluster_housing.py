# SISTEMAS INTELIGENTES AVANÇADOS
# Modelos não supervisionados (clusterização)
# Base: Boston Housing (HousingData.csv)
# Objetivo: agrupar imóveis em segmentos parecidos sem usar rótulos.

# ----------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------
import pandas as pd                                   # pandas: manipulação de dados em forma de tabela (DataFrame)
from sklearn.preprocessing import MinMaxScaler        # MinMaxScaler: normaliza valores numéricos para o intervalo [0, 1]
import pickle                                         # pickle: serializa objetos Python (salva/carrega modelos em disco)

# ----------------------------------------------------------------------
# 1. Abrir os dados
# ----------------------------------------------------------------------
# Lê o CSV usando ',' como separador (no Boston Housing o separador padrão é vírgula).
# O DataFrame 'dados' terá 506 linhas e 14 colunas (13 atributos + MEDV).
# Colunas: CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT, MEDV
dados = pd.read_csv('HousingData.csv', sep=',')

# ----------------------------------------------------------------------
# 1.1 Tratar valores ausentes (NA / NaN)
# ----------------------------------------------------------------------
# O HousingData.csv possui células 'NA' em algumas colunas (CRIM, ZN, INDUS, CHAS, AGE, LSTAT).
# Aqui preenchemos os NaN com a MEDIANA de cada coluna — é mais robusto que a média
# (a mediana não é puxada por outliers, e o Boston tem várias colunas com cauda longa).
dados = dados.fillna(dados.median(numeric_only=True))

# ----------------------------------------------------------------------
# 2. Normalizar os dados
# ----------------------------------------------------------------------
# 2.1 Separar atributos numéricos e atributos categóricos
# No Boston Housing TODAS as 14 colunas são numéricas. CHAS já vem como 0/1 (variável dummy
# do rio Charles), então não precisamos aplicar One-Hot Encoding em ninguém.
# Para manter o paralelo com a aula da Iris, criamos a "parte numérica" pegando todas as colunas.
dados_num = dados.copy()

# 2.2 Normalizar os dados numéricos
# -- Instanciar o normalizador
# Cria o objeto MinMaxScaler (apenas configurado, ainda sem aprender nada).
scaler = MinMaxScaler()

# -- Treinar o normalizador
# .fit() aprende o mínimo e o máximo de cada coluna numérica.
normalizador = scaler.fit(dados_num)

# -- Salvar o normalizador para uso posterior (na inferência e no descritor).
# 'wb' = write binary (escrita em modo binário).
pickle.dump(
    normalizador,
    open('normalizador_housing.pkl', 'wb')
)

# -- Normalizar os dados
# Aplica a fórmula (x - min) / (max - min) → cada valor fica entre 0 e 1.
# Obs.: aqui usa fit_transform por simetria com a aula, mas como já fizemos .fit() acima
# bastaria .transform(). O resultado é um array NumPy, não um DataFrame.
dados_num_norm = normalizador.fit_transform(dados_num)

# 2.3 (Não há atributos categóricos puramente textuais neste dataset)
# Se houvesse, este seria o ponto de aplicar pd.get_dummies(...).

# 2.4 Converter a matriz numérica normalizada de volta para DataFrame
# Damos os mesmos nomes de coluna originais, mantendo a ordem.
dados_norm = pd.DataFrame(
    dados_num_norm,
    columns=dados_num.columns
)
# print(dados_norm.columns)

# ----------------------------------------------------------------------
# 3. HIPERPARAMETRIZAR — encontrar o número ótimo de clusters
# ----------------------------------------------------------------------
from sklearn.cluster import KMeans                    # KMeans é o algoritmo de clusterização
import math                                           # math: funções matemáticas (sqrt, etc.)
import matplotlib.pyplot as plt                       # matplotlib: gráficos (usado no Elbow opcional)
from scipy.spatial.distance import cdist              # cdist: calcula distâncias entre conjuntos de pontos
import numpy as np                                    # numpy: operações vetoriais/matriciais

distortions = []  # lista que acumula a "distorção" (qualidade do agrupamento) para cada K

# Faixa de valores de K a testar.
# O Boston tem 506 amostras — usar range(1, 506) seria caríssimo. Limitamos a um intervalo
# prático (1 a 20). Isso é suficiente para ver o cotovelo na maioria dos datasets reais.
K = range(1, 21)

# Loop: treina um KMeans para cada K e mede a distorção média.
for i in K:
    # Cria e treina o KMeans com i clusters; random_state=42 garante reprodutibilidade
    # (mesma inicialização aleatória → mesmos centróides toda vez).
    cluster_model = KMeans(
        n_clusters=i,
        random_state=42
    ).fit(dados_norm)

    # Calcular e armazenar a distorção:
    # cdist devolve a distância euclidiana entre CADA ponto e CADA centróide (matriz N x i).
    # np.min(..., axis=1) pega, para cada linha, a menor distância → distância ao centróide MAIS PRÓXIMO.
    # Dividimos pelo nº de pontos e somamos → média das distâncias mínimas (= distorção).
    distortions.append(
        sum(
            np.min(
                cdist(dados_norm,
                      cluster_model.cluster_centers_,
                      'euclidean'),
                axis=1
            ) / dados_norm.shape[0]
        )
    )

# Bloco opcional para visualizar o "método do cotovelo" (Elbow Method).
# Está comentado para não travar a execução automatizada — basta descomentar para ver o gráfico.
# fig, ax = plt.subplots()
# ax.plot(K, distortions)
# ax.set(xlabel='n Clusters', ylabel='Distorcoes')
# ax.grid()
# plt.show()

# ----------------------------------------------------------------------
# 3.1 Determinar o K ótimo automaticamente (cotovelo matemático)
# ----------------------------------------------------------------------
# Em vez de "olhar" o cotovelo, traçamos uma reta entre o primeiro e o último ponto da curva
# de distorções e escolhemos o K cujo ponto está MAIS DISTANTE dessa reta.
# Essa é a fórmula da distância ponto-reta da geometria analítica.
x0 = K[0]
y0 = distortions[0]
xn = K[-1]
yn = distortions[-1]
distances = []
for i in range(len(distortions)):
    x = K[i]
    y = distortions[i]
    # Numerador: |(yn-y0)*x - (xn-x0)*y + xn*y0 - yn*x0|
    numerador = abs(
        (yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0
    )
    # Denominador: comprimento do vetor diretor da reta (norma euclidiana).
    denominador = math.sqrt(
        (yn - y0) ** 2 + (xn - x0) ** 2
    )
    # Distância perpendicular do ponto (K[i], distortions[i]) à reta inicial-final.
    distances.append(numerador / denominador)

# O número ótimo é o K com a maior distância perpendicular (= o "joelho" da curva).
numero_clusters_otimo = K[distances.index(np.max(distances))]
print('Número ótimo de clusters:', numero_clusters_otimo)

# ----------------------------------------------------------------------
# 4. Treinar o modelo definitivo com o K ótimo
# ----------------------------------------------------------------------
cluster_model = KMeans(
    n_clusters=numero_clusters_otimo,
    random_state=42
).fit(dados_norm)

# ----------------------------------------------------------------------
# 5. Salvar o modelo treinado para uso posterior
# ----------------------------------------------------------------------
# O descritor e a inferência vão carregar este .pkl em vez de retreinar.
pickle.dump(cluster_model, open('cluster_housing.pkl', 'wb'))

print('Modelo salvo em cluster_housing.pkl')
print('Normalizador salvo em normalizador_housing.pkl')
