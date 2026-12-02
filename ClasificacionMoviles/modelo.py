from pathlib import Path
from time import perf_counter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

VARIABLES = {'ram':'RAM (MB)', 'battery_power':'Batería (mAh)',
             'int_memory':'Almacenamiento (GB)', 'px_height':'Altura (px)',
             'px_width':'Anchura (px)'}
CLASES = ['Baja', 'Media', 'Alta', 'Muy alta']

def experimentar(datos):
    X, y = datos[list(VARIABLES)], datos['price_range']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2,
                                        random_state=42, stratify=y)
    modelos = {'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
               'Árbol de decisión': DecisionTreeClassifier(random_state=42)}
    filas, matrices = [], {}
    for nombre, modelo in modelos.items():
        inicio = perf_counter()
        modelo.fit(Xtr, ytr)
        ajuste = perf_counter() - inicio
        inicio = perf_counter()
        pred = modelo.predict(Xte)
        inferencia = perf_counter() - inicio
        filas.append({'Modelo':nombre, 'Exactitud':accuracy_score(yte,pred),
                      'F1 macro':f1_score(yte,pred,average='macro'),
                      'Ajuste (s)':ajuste, 'Predicción (s)':inferencia})
        matrices[nombre] = confusion_matrix(yte,pred,labels=range(4))
    return modelos, pd.DataFrame(filas), matrices

if __name__ == '__main__':
    datos = pd.read_csv(Path(__file__).with_name('train.csv'))
    _, resultados, matrices = experimentar(datos)
    print(resultados.to_string(index=False))
    for nombre, matriz in matrices.items():
        print(nombre, '\n', matriz)
    resultados.to_csv(Path(__file__).with_name('resultados.csv'), index=False)
