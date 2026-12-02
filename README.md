# Clasificación de pingüinos — CE_5073 3.1

Clasificación de las tres especies del dataset Palmer Penguins mediante regresión logística, SVM, árbol de decisión y KNN.

## Ejecución

```bash
conda create --name ce5073-penguins python=3.12
conda activate ce5073-penguins
conda install pandas seaborn scikit-learn ipykernel flask
python train.py
conda env export > environment.yml
python penguins_predict_app.py
```

Con el servidor en ejecución, abrir `notebooks/client.ipynb` en Visual Studio Code, seleccionar el entorno `ce5073-penguins` y ejecutar las ocho peticiones.

Los modelos se guardan en `models/`. Las predicciones devuelven la especie y su etiqueta numérica: 0 (Adelie), 1 (Chinstrap), 2 (Gentoo).
