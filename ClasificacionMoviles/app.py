from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from modelo import VARIABLES, CLASES, experimentar

st.set_page_config(page_title='Mobile Classifier', page_icon='📱', layout='wide')
st.title('Mobile Classifier')
st.caption('Clasificación supervisada de teléfonos móviles · KNN y árbol de decisión')
ruta = Path(__file__).with_name('train.csv')
if not ruta.exists():
    st.error('Falta train.csv. Descárgalo siguiendo el README y reinicia la aplicación.')
    st.stop()
datos = pd.read_csv(ruta)
if not set([*VARIABLES, 'price_range']).issubset(datos.columns):
    st.error('El CSV no contiene las columnas requeridas.')
    st.stop()
if datos[[*VARIABLES, 'price_range']].isna().any().any() or set(datos.price_range) != set(range(4)):
    st.error('El CSV debe contener las cuatro clases y no tener valores faltantes.')
    st.stop()

@st.cache_resource
def entrenar(df):
    return experimentar(df)

modelos, resultados, matrices = entrenar(datos)
a, b, c = st.tabs(['Datos', 'Comparación', 'Clasificar teléfono'])
with a:
    st.metric('Registros', len(datos))
    st.dataframe(datos[[*VARIABLES, 'price_range']].head(20))
    st.bar_chart(datos.price_range.map(dict(enumerate(CLASES))).value_counts().reindex(CLASES))
with b:
    st.dataframe(resultados, hide_index=True)
    st.bar_chart(resultados.set_index('Modelo')[['Exactitud','F1 macro']])
    columnas = st.columns(2)
    for columna, (nombre, matriz) in zip(columnas, matrices.items()):
        fig, ax = plt.subplots(figsize=(5,4))
        ConfusionMatrixDisplay(matriz, display_labels=CLASES).plot(ax=ax, colorbar=False)
        ax.set(title=nombre, xlabel='Predicción', ylabel='Clase real')
        columna.pyplot(fig)
        plt.close(fig)
with c:
    st.info('Introduce valores dentro del rango histórico del dataset. No es una tasación actual.')
    with st.form('telefono'):
        valores = {v: st.number_input(etiqueta, min_value=int(datos[v].min()),
                    max_value=int(datos[v].max()), value=int(datos[v].median()))
                   for v, etiqueta in VARIABLES.items()}
        enviar = st.form_submit_button('Clasificar teléfono')
    if enviar:
        if valores['px_height'] > valores['px_width']:
            st.warning('En este dataset la altura no debe superar la anchura.')
        else:
            nuevo = pd.DataFrame([valores], columns=list(VARIABLES))
            for columna, (nombre, modelo) in zip(st.columns(2), modelos.items()):
                columna.metric(nombre, CLASES[int(modelo.predict(nuevo)[0])])
