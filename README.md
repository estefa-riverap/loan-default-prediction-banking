# Predicción de Incumplimiento en Préstamos Bancarios (Loan Default Prediction)

Proyecto de ciencia de datos aplicado al sector bancario: predicción de si un cliente incumplirá el pago de un préstamo, y segmentación de clientes según su perfil de riesgo.

## Contexto y objetivo de negocio

En banca, anticipar el incumplimiento de pago (*default*) permite ajustar políticas de aprobación de crédito y mitigar pérdidas. Sin embargo, no todos los errores de un modelo cuestan lo mismo: negar un préstamo a un buen cliente (falso positivo) tiene un costo distinto al de aprobarlo a alguien que incumplirá (falso negativo). Este proyecto no se queda solo en el accuracy de los modelos: busca identificar qué modelo ofrece el mejor balance entre esos dos tipos de error, pensando en cómo se usaría realmente en un proceso de aprobación crediticia.

## Contenido del repositorio

| Notebook | Descripción |
|---|---|
| `01_preparacion_datos.ipynb` | Limpieza, tratamiento de atípicos, nulos y análisis de correlaciones |
| `02_seleccion_factores.ipynb` | Selección de variables relevantes (SelectKBest, relaciones lineales y no lineales) |
| `03_prediccion.ipynb` | Modelado y evaluación: Árbol de Decisión, Red Neuronal (MLP) y SVM |
| `04_clustering.ipynb` | Segmentación de clientes (K-Means) y perfilamiento de grupos de riesgo |

## Metodología

1. **Preparación de datos**: limpieza de valores atípicos, nulos y variables altamente correlacionadas.
2. **Selección de factores**: identificación de las variables con mayor poder predictivo sobre el incumplimiento.
3. **Modelado**: entrenamiento y comparación de tres algoritmos de clasificación (Árbol de Decisión, Red Neuronal, SVM), evaluados con matriz de confusión, curva ROC y exactitud.
4. **Interpretación de negocio**: análisis del trade-off entre falsos positivos y falsos negativos según el algoritmo, para orientar la elección del modelo hacia un caso de uso crediticio real.
5. **Clustering**: segmentación no supervisada de clientes para perfilamiento de riesgo, como insumo complementario al modelo predictivo.

## Tecnologías

- Python (pandas, numpy, matplotlib)
- scikit-learn (DecisionTreeClassifier, MLPClassifier, SVC, KMeans, métricas de evaluación)
- Jupyter Notebook

## Cómo ejecutar

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook
```

## Próximos pasos

- Incorporar análisis de explicabilidad (SHAP) sobre el modelo seleccionado
- Ajustar el umbral de decisión según distintos escenarios de apetito de riesgo
