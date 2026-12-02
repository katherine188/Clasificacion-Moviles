# Mobile Classifier

## Iniciar en VS Code (Windows)
1. Abre esta carpeta con Archivo > Abrir carpeta.
2. Descarga `train.csv` desde https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification o desde https://github.com/Mohsto/Mobile-price-classification/blob/main/train.csv (botón Download raw file). Guarda el archivo junto a app.py. No uses test.csv porque carece de etiquetas.
3. Abre Terminal > Nueva terminal y ejecuta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe modelo.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

En macOS/Linux usa `.venv/bin/python` en lugar de `.\.venv\Scripts\python.exe`. Abre http://localhost:8501 si no se abre automáticamente. Ctrl+C detiene el servidor.

## Experimento y defensa
- Datos: 5 características, cuatro clases históricas, división estratificada 80/20 con semilla 42.
- KNN con k=5 y escalado aprendido solo sobre entrenamiento; árbol CART con criterio Gini predeterminado.
- Ejecutar modelo.py genera resultados.csv e imprime matrices (filas reales, columnas predichas).
- Copiar los resultados reales al informe y diapositivas; no usar resultados sintéticos como evidencia del dataset original.
- En la interfaz, probar valores mínimos, medios y máximos; comparar ambas predicciones. No se garantiza que coincidan ni que sean válidas para teléfonos actuales.
- El CSV original y Streamlit no pudieron descargarse en el entorno de preparación. El núcleo fue comprobado con datos artificiales de prueba; falta ejecutar el experimento original y verificar la interfaz en el navegador.
- Confirmar las orientaciones completas del profesor y aceptación de bibliotecas existentes.
