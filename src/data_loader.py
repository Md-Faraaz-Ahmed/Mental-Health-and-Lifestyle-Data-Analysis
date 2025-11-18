"""
data_loader.py
- Loads Mental_Health_Lifestyle_Dataset.csv from ../data/
- Performs safe parsing, dtype normalization, basic cleaning, and optional generation
  of a small synthetic supplement (NOT required since your file has 3000 rows).
- Exposes load_dataset(path=None, min_rows=1000)
"""
import os
from typing import Optional
import pandas as pd
import numpy as np

DEFAULT_FILENAME = "Mental_Health_Lifestyle_Dataset.csv"
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', DEFAULT_FILENAME)

# Column canonicalization mapping (maps possible variations -> canonical)
_COLMAP = {
    'country': 'Country',
    'age': 'Age',
    'gender': 'Gender',
    'exercise level': 'Exercise Level',
    'exercise_level': 'Exercise Level',
    'diet type': 'Diet Type',
    'diet_type': 'Diet Type',
    'sleep hours': 'Sleep Hours',
    'sleep_hours': 'Sleep Hours',
    'stress level': 'Stress Level',
    'stress_level': 'Stress Level',
    'mental health condition': 'Mental Health Condition',
    'mental_health_condition': 'Mental Health Condition',
    'work hours per week': 'Work Hours per Week',
    'work_hours_per_week': 'Work Hours per Week',
    'screen time per day (hours)': 'Screen Time per Day (Hours)',
    'screen_time_per_day_hours': 'Screen Time per Day (Hours)',
    'social interaction score': 'Social Interaction Score',
    'happiness score': 'Happiness Score',
    'happiness_score': 'Happiness Score'
}

def _canonicalize_columns(cols):
    out = []
    for c in cols:
        key = c.strip().lower()
        out.append(_COLMAP.get(key, c.strip()))
    return out

def generate_synthetic(n=1200, seed=0):
    """Generate a synthetic dataset with the schema used in this project.
    Only used if the file is missing or too small. Keep n >= 1000 by default."""
    rng = np.random.default_rng(seed)
    country = rng.choice(['USA','India','UK','Canada','Australia','Other'], n, p=[0.25,0.25,0.15,0.1,0.1,0.15])
    age = rng.integers(18, 75, n)
    gender = rng.choice(['Male','Female','Other'], n, p=[0.45,0.45,0.10])
    exercise = rng.choice(['None','Low','Moderate','High'], n, p=[0.15,0.45,0.3,0.1])
    diet = rng.choice(['Omnivore','Vegetarian','Vegan','Pescatarian','Other'], n, p=[0.6,0.15,0.05,0.1,0.1])
    sleep = np.clip(rng.normal(7, 1.2, n), 2, 12)
    stress = rng.choice(['Low','Moderate','High'], n, p=[0.45,0.4,0.15])
    conditions = rng.choice(['None','Depression','Anxiety','PTSD','Bipolar'], n, p=[0.5,0.2,0.18,0.07,0.05])
    work_hours = np.clip(rng.normal(40, 12, n).round().astype(int), 0, 100)
    screen = np.clip(rng.normal(4, 2.5, n), 0, 18)
    social = np.clip(rng.normal(5, 3.5, n), 0, 40)
    # Happiness between 1 and 10
    base = 6 + (sleep - 7) * 0.4 + (exercise == 'High')*1.0 - (work_hours-40)/50 - (screen-4)/6
    noise = rng.normal(0, 1.3, n)
    happiness = np.clip((base + noise).round(2), 1.0, 10.0)

    df = pd.DataFrame({
        'Country': country,
        'Age': age,
        'Gender': gender,
        'Exercise Level': exercise,
        'Diet Type': diet,
        'Sleep Hours': sleep.round(2),
        'Stress Level': stress,
        'Mental Health Condition': conditions,
        'Work Hours per Week': work_hours,
        'Screen Time per Day (Hours)': screen.round(2),
        'Social Interaction Score': social.round(2),
        'Happiness Score': happiness
    })
    return df

def load_dataset(path: Optional[str] = None, min_rows: int = 1000) -> pd.DataFrame:
    """Load dataset from CSV path (optional).
    If missing or too small, generate synthetic data. Returns a cleaned DataFrame.
    """
    if path is None:
        path = os.path.abspath(DEFAULT_PATH)

    if os.path.exists(path):
        df = pd.read_csv(path)
        # canonicalize column names when obvious
        df.columns = _canonicalize_columns(df.columns)
        # Basic type hints & conversions for missing numeric parsing
        # Coerce numeric columns with many non-numeric tokens
        numeric_candidates = ['Age','Sleep Hours','Work Hours per Week','Screen Time per Day (Hours)','Social Interaction Score','Happiness Score']
        for c in numeric_candidates:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        # Trim whitespace for object columns
        for c in df.select_dtypes(include='object').columns:
            df[c] = df[c].astype(str).str.strip().replace({'nan': None})
        # If dataset smaller than min_rows, optionally augment with synthetic rows
        if len(df) < min_rows:
            print(f"[data_loader] Warning: found {len(df)} rows (<{min_rows}). Generating synthetic supplement.")
            gen = generate_synthetic(n=min_rows)
            # If columns match well, concat
            common = set(df.columns).intersection(set(gen.columns))
            if len(common) >= 6:
                df = pd.concat([df, gen], ignore_index=True)
            else:
                df = gen
    else:
        print(f"[data_loader] File not found at {path}. Generating synthetic dataset with {min_rows} rows.")
        df = generate_synthetic(n=min_rows)

    # Final housekeeping: reorder to canonical schema (if present)
    canonical_order = ['Country','Age','Gender','Exercise Level','Diet Type','Sleep Hours','Stress Level','Mental Health Condition','Work Hours per Week','Screen Time per Day (Hours)','Social Interaction Score','Happiness Score']
    cols_present = [c for c in canonical_order if c in df.columns]
    other_cols = [c for c in df.columns if c not in cols_present]
    df = df[cols_present + other_cols]
    df = df.reset_index(drop=True)
    return df
