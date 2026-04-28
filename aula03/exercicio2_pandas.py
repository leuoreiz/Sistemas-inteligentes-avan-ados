"""
========================================================================
AULA 03 - NORMALIZACAO DE DADOS COM PANDAS (MATERIAL DE PROVA)
========================================================================

Resolve os dois exercicios usando APENAS pandas:

  Exercicio 1: MinMax Scaler, Label Encoding, One Hot Encoding (+ reversao),
               testado com 'dados_normalizar (1).csv'.
  Exercicio 2: transformar uma nova instancia bruta (cor='azul') na
               estrutura one-hot do treino [cor_azul, cor_verde, cor_vermelho].

No final tem uma secao "PEGADINHAS DE PROVA" com perguntas tipicas no
formato "quero mudar X, como faco?" e a resposta em codigo.

------------------------------------------------------------------------
RESUMO TEORICO RAPIDO
------------------------------------------------------------------------
- MinMax:  x_norm = (x - min) / (max - min)        ->  intervalo [0,1]
           x      = x_norm * (max - min) + min     ->  reversao

- Label Encoding: cada categoria vira um inteiro (F=0, M=1).
  CUIDADO: o modelo pode interpretar 1 > 0 como ordem.
  Use em dados ORDINAIS ou na variavel alvo.

- One Hot Encoding (OHE): cria uma coluna binaria por categoria.
  cor in {azul, verde, vermelho} -> [cor_azul, cor_verde, cor_vermelho].
  Sem ordem falsa, mas aumenta o numero de colunas.
========================================================================
"""

import pandas as pd


# ============================================================
# CARREGAMENTO DO CSV
# ============================================================
# >>> pd.read_csv("arquivo.csv", sep=";", decimal=",")
#     Le um CSV e devolve um DataFrame.
#       sep      = caractere separador entre colunas (',' por padrao).
#       decimal  = caractere usado como separador decimal
#                  (',' no Brasil; sem isso, '2,05' viraria string).
#       header   = linha do cabecalho (default 0); use header=None se nao tiver.
#       encoding = ex. 'utf-8', 'latin-1' quando aparecem acentos errados.
df = pd.read_csv("dados_normalizar (1).csv", sep=";", decimal=",")

print("=" * 60)
print("DADOS ORIGINAIS")
print("=" * 60)

# >>> df.head(n=5) / df.tail(n=5)
#     Mostra as n primeiras / ultimas linhas. Util para inspecao rapida.
print(df.head())

# >>> df.dtypes
#     Tipo de cada coluna (int64, float64, object, etc.).
#     'object' geralmente significa string.
print("Tipos:\n", df.dtypes, "\n")


# ============================================================
# 1) MIN-MAX SCALER  (colunas numericas)
# ------------------------------------------------------------
# Formula: (x - min) / (max - min)
# Salvamos min/max num dicionario para conseguir REVERTER depois.
# ============================================================
colunas_num = ["idade", "altura", "Peso"]

minmax_params = {}                   # guarda (min, max) de cada coluna
# >>> df.copy()
#     Devolve uma COPIA do DataFrame. Sem isso, alterar a copia
#     altera o original (porque seria so uma referencia).
df_minmax = df.copy()

for col in colunas_num:
    # >>> df["coluna"].min() / .max() / .mean() / .unique()
    #     Estatisticas / valores unicos de uma coluna.
    minimo, maximo = df[col].min(), df[col].max()
    minmax_params[col] = (minimo, maximo)
    df_minmax[col] = (df[col] - minimo) / (maximo - minimo)

print("=" * 60)
print("APOS MIN-MAX")
print("=" * 60)
print(df_minmax.head())
print("Parametros:", minmax_params, "\n")

# Reversao do MinMax:  x = x_norm * (max - min) + min
df_minmax_rev = df_minmax.copy()
for col, (minimo, maximo) in minmax_params.items():
    df_minmax_rev[col] = df_minmax[col] * (maximo - minimo) + minimo
print("REVERTIDO:")
print(df_minmax_rev.head(), "\n")


# ============================================================
# 2) LABEL ENCODING  (coluna 'sexo')
# ============================================================
# >>> pd.factorize(serie)
#     Faz LABEL ENCODING. Retorna uma TUPLA (codigos, categorias):
#       codigos    = array de inteiros (a coluna ja codificada).
#       categorias = array com as categorias na ORDEM DE APARICAO
#                    (NAO em ordem alfabetica!).
#     Para reverter:  categorias[codigos]
#     Se quiser ordem fixa, use Series.map({...}) — ver pegadinha P2.
codigos, categorias = pd.factorize(df["sexo"])

df_label = df.copy()
df_label["sexo"] = codigos

print("=" * 60)
print("APOS LABEL ENCODING")
print("=" * 60)
print(df_label.head())
print("Mapa codigo->categoria:", dict(enumerate(categorias)), "\n")

# Reversao: usa o array 'categorias' guardado.
df_label_rev = df_label.copy()
df_label_rev["sexo"] = categorias[df_label["sexo"]]
print("REVERTIDO:")
print(df_label_rev.head(), "\n")


# ============================================================
# 3) ONE HOT ENCODING  (coluna 'sexo')
# ============================================================
# >>> pd.get_dummies(df, columns=[...], prefix=..., prefix_sep="_",
#                    dtype=int, drop_first=False)
#     Faz ONE HOT ENCODING. Para cada categoria de cada coluna em
#     'columns', cria uma coluna binaria nova.
#       columns    = lista das colunas categoricas a transformar.
#                    Se omitido, pega TODAS as colunas object/category.
#       prefix     = prefixo das novas colunas (ex.: 'cor' -> cor_azul).
#       prefix_sep = separador entre prefixo e categoria (default '_').
#       dtype      = tipo das celulas. SEM 'int', vira True/False.
#       drop_first = se True, descarta a 1a categoria (evita multicolinearidade
#                    em modelos lineares — ver pegadinha P3).
df_ohe = pd.get_dummies(df, columns=["sexo"], prefix="sexo",
                        prefix_sep="_", dtype=int)

print("=" * 60)
print("APOS ONE HOT ENCODING")
print("=" * 60)
print(df_ohe.head())

# Salvamos as colunas geradas (importante para reusar a estrutura no Exerc. 2).
colunas_ohe_sexo = [c for c in df_ohe.columns if c.startswith("sexo_")]
print("Colunas OHE geradas:", colunas_ohe_sexo, "\n")

# >>> pd.from_dummies(df_ohe, sep="_")
#     REVERSAO do get_dummies. Pega so as colunas one-hot e devolve a
#     coluna original. EXIGE DataFrame, nao Series.
df_ohe_rev = df_ohe.copy()
df_ohe_rev["sexo"] = pd.from_dummies(df_ohe[colunas_ohe_sexo], sep="_")

# >>> df.drop(columns=[...])
#     Remove as colunas listadas e retorna um novo DataFrame.
df_ohe_rev = df_ohe_rev.drop(columns=colunas_ohe_sexo)

print("REVERTIDO:")
print(df_ohe_rev.head(), "\n")


# ============================================================
# EXERCICIO 2 - reestruturar nova instancia
# ------------------------------------------------------------
# Cenario do enunciado: o treino tem cor in {azul, verde, vermelho}.
# Chega uma nova instancia BRUTA (cor='azul') e ela tem que sair
# no formato [cor_azul, cor_verde, cor_vermelho] do treino.
# ============================================================
print("=" * 60)
print("EXERCICIO 2 - nova instancia")
print("=" * 60)

# >>> pd.DataFrame({"col": [...]})
#     Cria um DataFrame a partir de dicionario.
#     Util para montar instancias de teste rapidas.
df_treino = pd.DataFrame({"cor": ["vermelho", "azul", "verde", "azul"]})

df_treino_ohe = pd.get_dummies(df_treino, prefix="cor",
                               prefix_sep="_", dtype=int)
colunas_treino = list(df_treino_ohe.columns)        # estrutura oficial

print("Treino apos OHE:")
print(df_treino_ohe)
print("Colunas oficiais:", colunas_treino, "\n")

# A nova instancia chega no formato BRUTO:
nova = pd.DataFrame({"cor": ["azul"]})

# Passo 1: get_dummies normalmente — so cria a coluna que aparece
#          (no caso, 'cor_azul'). Sozinho NAO basta, porque faltam
#          cor_verde e cor_vermelho.
nova_ohe = pd.get_dummies(nova, prefix="cor", prefix_sep="_", dtype=int)

# Passo 2 (PULO DO GATO):
# >>> df.reindex(columns=lista, fill_value=0)
#     Forca o DataFrame a ter EXATAMENTE as colunas da lista, na
#     ordem informada.
#       - colunas que faltam viram fill_value (0).
#       - colunas extras sao removidas.
#     Equivale ao "handle_unknown='ignore'" do sklearn quando a nova
#     instancia traz uma categoria que nao existia no treino.
nova_alinhada = nova_ohe.reindex(columns=colunas_treino, fill_value=0)

# >>> df.to_dict("records")
#     Transforma o DataFrame em uma lista de dicionarios (uma por linha).
#     Util pra debugar / imprimir bonitinho.
print("Nova instancia bruta:", nova.to_dict("records"))
print("Apos transformacao:")
print(nova_alinhada, "\n")


# ============================================================================
# ============================================================================
#              PEGADINHAS DE PROVA  ("quero mudar X, como faco?")
# ============================================================================
# ============================================================================
print("=" * 60)
print("PEGADINHAS DE PROVA")
print("=" * 60)

# ----------------------------------------------------------------------------
# P1) "Quero escalar para o intervalo [-1, 1] em vez de [0, 1]."
# ----------------------------------------------------------------------------
# Formula generica:  x_norm = a + (x - min) * (b - a) / (max - min)
# com [a, b] = [-1, 1].
a, b = -1, 1
col = "idade"
mn, mx = df[col].min(), df[col].max()
escalado = a + (df[col] - mn) * (b - a) / (mx - mn)
print("P1 - idade em [-1,1]:", escalado.head().tolist())


# ----------------------------------------------------------------------------
# P2) "Quero forcar a ordem do Label Encoding (F=1, M=0)."
# ----------------------------------------------------------------------------
# pd.factorize NAO garante ordem alfabetica. Para ordem fixa, use .map():
# >>> serie.map({"F": 0, "M": 1})
#     Substitui cada valor da Serie pelo valor correspondente do dicionario.
#     Valores que NAO estao no dict viram NaN.
mapa_sexo = {"F": 1, "M": 0}
df_label_fixo = df.copy()
df_label_fixo["sexo"] = df["sexo"].map(mapa_sexo)
print("P2 - sexo F=1, M=0:", df_label_fixo["sexo"].head().tolist())

# Reversao: dict invertido.
inv = {v: k for k, v in mapa_sexo.items()}
print("P2 - revertido:", df_label_fixo["sexo"].head().map(inv).tolist())


# ----------------------------------------------------------------------------
# P3) "Quero remover a primeira coluna do OHE (drop_first) para evitar
#      multicolinearidade em modelos lineares."
# ----------------------------------------------------------------------------
# drop_first=True descarta a primeira categoria.
# Ex.: sexo {F,M} -> sai so 'sexo_M' (F vira a categoria de referencia).
df_ohe_drop = pd.get_dummies(df, columns=["sexo"], drop_first=True, dtype=int)
print("P3 - colunas com drop_first:",
      [c for c in df_ohe_drop.columns if "sexo" in c])


# ----------------------------------------------------------------------------
# P4) "Quero mudar o separador/prefix do OHE."
# ----------------------------------------------------------------------------
# Basta mexer em prefix e prefix_sep.
df_ohe_sep = pd.get_dummies(df, columns=["sexo"], prefix="genero",
                            prefix_sep="-", dtype=int)
print("P4 - colunas com novo prefix/sep:",
      [c for c in df_ohe_sep.columns if "genero" in c])


# ----------------------------------------------------------------------------
# P5) "Chega uma nova instancia com cor='amarelo' que NAO existia no treino.
#      Como o codigo se comporta?"
# ----------------------------------------------------------------------------
# get_dummies cria 'cor_amarelo'. O reindex(columns=colunas_treino) DESCARTA
# essa coluna e mantem cor_azul/cor_verde/cor_vermelho todas em 0.
# E o equivalente ao handle_unknown='ignore' do sklearn.
nova_desc = pd.DataFrame({"cor": ["amarelo"]})
nova_desc_alinhada = (
    pd.get_dummies(nova_desc, prefix="cor", prefix_sep="_", dtype=int)
      .reindex(columns=colunas_treino, fill_value=0)
)
print("P5 - cor='amarelo' (desconhecida):")
print(nova_desc_alinhada)


# ----------------------------------------------------------------------------
# P6) "Quero aplicar MinMax SOMENTE em uma coluna."
# ----------------------------------------------------------------------------
df_uma = df.copy()
df_uma["altura"] = (df["altura"] - df["altura"].min()) / \
                   (df["altura"].max() - df["altura"].min())
print("P6 - so altura normalizada:", df_uma["altura"].head().tolist())


# ----------------------------------------------------------------------------
# P7) "Como aplicar MinMax em VARIAS colunas de uma vez sem fazer for?"
# ----------------------------------------------------------------------------
# Operacao vetorizada em todo um sub-DataFrame:
sub = df[colunas_num]
df_vec = df.copy()
df_vec[colunas_num] = (sub - sub.min()) / (sub.max() - sub.min())
print("P7 - 3 colunas de uma vez:")
print(df_vec.head(2))


# ----------------------------------------------------------------------------
# P8) "Como reverter o OHE de UMA SO linha?"
# ----------------------------------------------------------------------------
# from_dummies exige DataFrame, nao Series.
# >>> df.iloc[i]  vs  df.iloc[[i]]
#     df.iloc[1]   -> Series  (linha 1 como vetor).
#     df.iloc[[1]] -> DataFrame com 1 linha (note os DOIS colchetes!).
#     df.iloc[1:3] -> DataFrame com as linhas 1 e 2.
linha = df_ohe.iloc[[0]][colunas_ohe_sexo]      # DataFrame com 1 linha
print("P8 - reversao de 1 linha:",
      pd.from_dummies(linha, sep="_").iloc[0].to_dict())


# ----------------------------------------------------------------------------
# P9) "Quero usar os mesmos min/max do treino para normalizar dados de TESTE."
# ----------------------------------------------------------------------------
# REGRA DE OURO: NUNCA recalcule min/max no teste — usa os do treino.
# Senao voce introduz "data leakage" (vazamento de informacao do teste).
mn_treino, mx_treino = df["idade"].min(), df["idade"].max()
df_teste = pd.DataFrame({"idade": [25, 200]})    # 200 esta fora do intervalo!
df_teste["idade_norm"] = (df_teste["idade"] - mn_treino) / (mx_treino - mn_treino)
print("P9 - teste normalizado com params do treino (pode passar de 1):")
print(df_teste)


# ----------------------------------------------------------------------------
# P10) "Quero a coluna 'sexo' como categoria com ORDEM definida (categorical)."
# ----------------------------------------------------------------------------
# >>> pd.Categorical(serie, categories=[...], ordered=True)
#     Transforma a coluna em tipo categorico com ORDEM definida.
#       .cat.codes -> codigos inteiros respeitando essa ordem.
#     Alternativa ao map() quando a ordem importa para o modelo
#     (ex.: 'baixo' < 'medio' < 'alto').
df_cat = df.copy()
df_cat["sexo"] = pd.Categorical(df["sexo"], categories=["M", "F"], ordered=True)
df_cat["sexo_cod"] = df_cat["sexo"].cat.codes      # M=0, F=1 (ordem que pedi)
print("P10 - codes com ordem M,F:",
      df_cat[["sexo", "sexo_cod"]].head().values.tolist())


# ----------------------------------------------------------------------------
# P11) "Quero TODAS as colunas categoricas de uma vez no get_dummies."
# ----------------------------------------------------------------------------
# Sem 'columns', get_dummies pega TODAS as colunas object/category.
df_todas = pd.get_dummies(df, dtype=int)
print("P11 - colunas finais:", list(df_todas.columns))


# ----------------------------------------------------------------------------
# P12) "Como ordenar as colunas do OHE em uma ordem customizada?"
# ----------------------------------------------------------------------------
# get_dummies ja ordena alfabeticamente por padrao. Para outra ordem,
# basta fazer reindex no fim:
ordem_custom = ["sexo_M", "sexo_F"]
df_ordem = df_ohe.reindex(
    columns=[c for c in df_ohe.columns if c not in colunas_ohe_sexo] + ordem_custom
)
print("P12 - colunas reordenadas:", list(df_ordem.columns))


# ----------------------------------------------------------------------------
# P13) "O CSV esta vindo com a coluna 'altura' como string ('2,05'). Como ler?"
# ----------------------------------------------------------------------------
# Resposta direta: pd.read_csv(..., decimal=',')   (ja foi feito no comeco).
# Se o decimal nao foi tratado no read_csv, da pra consertar com:
# >>> serie.str.replace(",", ".")
#     Operacoes de string vetorizadas em uma coluna de texto.
#   df["altura"] = df["altura"].str.replace(",", ".").astype(float)


# ----------------------------------------------------------------------------
# P14) "Como aplicar a mesma normalizacao em um NOVO DataFrame depois?"
# ----------------------------------------------------------------------------
# Salve os parametros (minmax_params, mapa_sexo, colunas_treino) e reaproveite.
# Foi exatamente o que fizemos: minmax_params guarda (min,max) por coluna,
# colunas_treino guarda a estrutura do OHE — bastam esses dicionarios para
# transformar dados novos do mesmo jeito que o treino.

print("\n" + "=" * 60)
print("FIM. Use as pegadinhas acima como roteiro de revisao.")
print("=" * 60)
