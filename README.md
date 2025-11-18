# Mental Health Lifestyle Project

## Overview
Interactive Python project analyzing `Mental_Health_Lifestyle_Dataset.csv`. Includes EDA, visualizations, hypothesis tests, regression, and classification. Streamlit UI included.

## Structure

## Quick start (VS Code)
1. Open folder in VS Code.
2. Create a virtual environment:
   - `python -m venv .venv`
   - Windows: `.venv\Scripts\activate`
   - macOS / Linux: `source .venv/bin/activate`
3. Install deps:
   - `pip install -r requirements.txt`
4. Run the Streamlit app:
   - `streamlit run src/app.py`
5. Or run the notebook:
   - `pip install jupyterlab`
   - `jupyter lab` and copy notebook cells into a new notebook.

## Notes
- The loader will canonicalize column names — if your CSV uses slightly different headers it attempts to map them.
- The notebook and app use the columns detected in your uploaded file. If you add new columns, update the lists in `app.py` or the notebook.

## Suggested next steps
- Feature engineering (sleep deprivation flag, high workload, etc.)
- Hyperparameter tuning for classification
- Model explainability with SHAP
