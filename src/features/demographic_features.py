"""
src/features/demographic_features.py
=====================================
Extracts demographic features from the patient metadata dictionary.

LEARNING NOTE – Why these features matter for cognitive impairment prediction:
  - Age: The single strongest risk factor for cognitive impairment and dementia.
    Risk doubles every ~5 years after age 65.
  - Sex: Women have a higher lifetime risk of Alzheimer's (partly due to longer
    life expectancy), and there are hormonal/genetic factors (e.g., APOE4).
  - BMI: Obesity is associated with cardiovascular risk and neuroinflammation,
    both mechanisms of cognitive decline.
  - Race/Ethnicity: Important for fairness and for capturing unmeasured social
    determinants of health (e.g., access to care, health disparities).

Output vector layout (11 features):
  [0]       Age (continuous, float)
  [1..3]    Sex one-hot: [Female, Male, Unknown]
  [4..8]    Race one-hot: [Asian, Black, Other, Unavailable, White]
  [9]       BMI (continuous, float)
  [10]      Ethnicity: 1 = Hispanic, 0 = Not Hispanic/Unknown
"""

import numpy as np
import sys
import os

# Allow importing from project root (where helper_code.py lives)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from helper_code import load_age, load_sex, load_bmi, get_standardized_race, get_standardized_ethnicity

# Constants for one-hot encoding orders (keep consistent with model!)
RACE_CATEGORIES = ['Asian', 'Black', 'Others', 'Unavailable', 'White']
SEX_CATEGORIES  = ['Female', 'Male', 'Unknown']


def extract_demographic_features(data: dict) -> np.ndarray:
    """
    Converts raw patient metadata into a fixed-length numeric feature vector.

    Args:
        data (dict): Row from demographics.csv loaded via load_demographics().

    Returns:
        np.ndarray: Feature vector of length 11.
    """
    # -----------------------------------------------------------------------
    # 1. Age  (1 feature)
    # -----------------------------------------------------------------------
    # WHY: Age is the strongest predictor of dementia. We keep it continuous
    # rather than binning, so the model can find the exact inflection point.
    age = np.array([load_age(data)])

    # -----------------------------------------------------------------------
    # 2. Sex  (3 one-hot features: Female / Male / Unknown)
    # -----------------------------------------------------------------------
    # WHY: One-hot encoding prevents the model from treating sex as ordinal
    # (i.e., assuming Male > Female numerically). "Unknown" handles missing data.
    sex_str = load_sex(data)
    sex_vec = np.zeros(len(SEX_CATEGORIES))
    if sex_str in SEX_CATEGORIES:
        sex_vec[SEX_CATEGORIES.index(sex_str)] = 1
    else:
        sex_vec[2] = 1  # Default: Unknown

    # -----------------------------------------------------------------------
    # 3. Race  (5 one-hot features)
    # -----------------------------------------------------------------------
    # WHY: Race captures social determinants of health that influence access
    # to care, diet, stress levels, and treatment — all relevant to dementia.
    race_str = get_standardized_race(data)
    race_vec = np.zeros(len(RACE_CATEGORIES))
    race_lower = race_str.lower()
    race_mapping = {r.lower(): i for i, r in enumerate(RACE_CATEGORIES)}
    race_vec[race_mapping.get(race_lower, 2)] = 1  # Default: Others

    # -----------------------------------------------------------------------
    # 4. BMI  (1 feature)
    # -----------------------------------------------------------------------
    # WHY: Both obesity (BMI>30) and underweight (BMI<18.5) are associated
    # with accelerated cognitive decline via different pathways.
    bmi = np.array([load_bmi(data)])

    # -----------------------------------------------------------------------
    # 5. Hispanic Ethnicity  (1 binary feature)
    # -----------------------------------------------------------------------
    # WHY: Hispanic populations have a different dementia risk profile and are
    # underrepresented in studies. Capturing this improves model equity.
    ethnicity_str = get_standardized_ethnicity(data)
    hispanic = np.array([1.0 if ethnicity_str == 'Hispanic' else 0.0])

    # -----------------------------------------------------------------------
    # Concatenate: 1 + 3 + 5 + 1 + 1 = 11 features
    # -----------------------------------------------------------------------
    return np.concatenate([age, sex_vec, race_vec, bmi, hispanic])
