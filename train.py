import pickle
from pathlib import Path
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from penguins_predict_service import categorical, numerical, species

# Preparación de los datos
df = sns.load_dataset('penguins')[['species'] + categorical + numerical]
print('Filas originales:', len(df))
print('Valores nulos por columna:')
print(df.isna().sum())
df = df.dropna().copy()
df['sex'] = df['sex'].str.lower()
df['species'] = df['species'].map({name: code for code, name in species.items()})
print('Filas sin valores nulos:', len(df))
print(df.head())

df_train, df_test = train_test_split(df, test_size=0.2,
                                    random_state=1, stratify=df['species'])
df_train = df_train.copy()
df_test = df_test.copy()
y_train = df_train.pop('species').values
y_test = df_test.pop('species').values
print('Entrenamiento:', len(df_train), '| Prueba:', len(df_test))
print('Especies:', species)

# Estandarización de las variables numéricas
sc = StandardScaler()
sc.fit(df_train[numerical])
df_train[numerical] = sc.transform(df_train[numerical])
df_test[numerical] = sc.transform(df_test[numerical])

# Codificación one-hot
train_dict = df_train[categorical + numerical].to_dict(orient='records')
test_dict = df_test[categorical + numerical].to_dict(orient='records')
dv = DictVectorizer(sparse=False)
dv.fit(train_dict)
X_train = dv.transform(train_dict)
X_test = dv.transform(test_dict)
print('Características:', dv.get_feature_names_out())

# Regresión logística
lr = OneVsRestClassifier(LogisticRegression(C=100.0, random_state=1,
                                           solver='lbfgs'))
lr.fit(X_train, y_train)

# SVM
svm = SVC(kernel='linear', C=1.0, random_state=1)
svm.fit(X_train, y_train)

# Árbol de decisión
tree_model = DecisionTreeClassifier(criterion='gini', max_depth=4,
                                    random_state=1)
tree_model.fit(X_train, y_train)

# KNN
knn = KNeighborsClassifier(n_neighbors=3, p=2, metric='minkowski')
knn.fit(X_train, y_train)

# Evaluación y serialización
Path('models').mkdir(exist_ok=True)
models = {'regresion-logistica': lr, 'svm': svm,
          'arbol-decision': tree_model, 'knn': knn}
for name, model in models.items():
    y_pred = model.predict(X_test)
    print(name, '| Train accuracy:', round(model.score(X_train, y_train), 4),
          '| Test accuracy:', round((y_pred == y_test).mean(), 4))
    with open('models/' + name + '.pck', 'wb') as f:
        pickle.dump((dv, sc, model), f)
