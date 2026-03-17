# Aplicación de Predicción de Supervivencia en el Titanic

## Descripción General
Este proyecto implementa una aplicación web en Streamlit para estimar la probabilidad de supervivencia de un pasajero del Titanic mediante un modelo de machine learning previamente entrenado.

La aplicación incorpora:
- Contexto histórico y visualizaciones descriptivas.
- Formulario interactivo para captura del perfil del pasajero.
- Predicción probabilística con factores explicativos del resultado.

## Estructura del Repositorio
- `app.py`: punto de entrada de Streamlit y orquestación del flujo principal de la interfaz.
- `src/titanic_utils.py`: utilidades de preparación de datos y funciones de explicación de predicción.
- `src/ui.py`: utilidades de interfaz, incluida la inyección de estilos.
- `styles/app.css`: hoja de estilos externa para tema visual y componentes.
- `models/modelo_titanic.pkl`: artefacto del modelo entrenado utilizado por la aplicación.
- `data/raw/`: conjuntos de datos originales.
- `data/processed/`: datos procesados generados durante el análisis.
- `notebooks/`: cuadernos de exploración y análisis.

## Requisitos
- Python 3.10 o superior.
- `pip`.

Las dependencias se encuentran en `requirements.txt`.

## Instalación
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución
```bash
streamlit run app.py
```

## Esquema de Entrada del Modelo
El pipeline de inferencia utiliza las siguientes variables de entrada:
- `Pclass`
- `Age`
- `SibSp`
- `Parch`
- `Fare`
- `male`
- `Q`
- `S`

Estas variables se generan a partir del formulario y se codifican en la función `prepare_input` ubicada en `src/titanic_utils.py`.

## Notas de Desarrollo
- Los estilos se externalizan en `styles/app.css` para mantener `app.py` centrado en la lógica de aplicación.
- Las funciones auxiliares están organizadas en `src/` para mejorar mantenibilidad, reutilización y testabilidad.
- Para garantizar reproducibilidad, se recomienda mantener consistencia entre el pipeline de entrenamiento y el pipeline de inferencia.

## Flujo Sugerido de Git
```bash
git init
git add .
git commit -m "Initial commit"
```

Posteriormente, configure el repositorio remoto y publique la rama `main`.

## Licencia
Actualmente el proyecto no incluye archivo de licencia. Si planea distribución pública, añada un archivo `LICENSE` apropiado.
