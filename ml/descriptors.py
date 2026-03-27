"""
ml/descriptors.py
=================

"""

import numpy as np
import pandas as pd
from typing import Optional

NaN = np.nan



polymer_features = [
        'DEN','MEL','GLA','SUR',
        'TES','TEM','ELO',
        'THE','COE',
        'WAT','SOL','DIE',
        'REF',
        'FLO','INT','HIL','MON','CRY','MOL'
    ]

process_features = ['DIS','VOL','CON','FEE']
target = 'DIM'

ALL_FEATURES = polymer_features + process_features
    
    
polymer_properties = {
    "PCL": {
        "DEN":1.14,"MEL":60,"GLA":-60,"SUR":33,
        "TES":40,"TEM":0.4,"ELO":700,
        "THE":0.25,"COE":80,
        "WAT":5,"SOL":22,"DIE":5,
        "REF":1.46,
        "FLO":1.8,"INT":2.0,"HIL":23,"MON":114,"CRY":40,"MOL":3.0
    },
    "GL": {
        "DEN":1.35,"MEL":100,"GLA":75,"SUR":45,
        "TES":80,"TEM":2.5,"ELO":8,
        "THE":0.2,"COE":60,
        "WAT":30,"SOL":30,"DIE":8,
        "REF":1.53,
        "FLO":0.5,"INT":1.0,"HIL":30,"MON":75,"CRY":0,"MOL":2.5
    }
}

def make_polymer_descriptor(polymer_name: str) -> dict:
    """Return polymer descriptor dict. Unknown → zeros."""
    desc = polymer_properties.get(polymer_name, {k: 0.0 for k in polymer_features})
    return desc

def expand_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remplace les colonnes DEN, MEL, etc. par les valeurs du polymère choisi.
    """
    df_expanded = df.copy()

    # Liste des 19 propriétés
    feature_names = list(next(iter(polymer_properties.values())).keys())

    # Remplacer les valeurs selon polymer_1
    def fill_properties(row):
        polymer = row['polymer_1']
        if polymer in polymer_properties:
            for feat in feature_names:
                row[feat] = polymer_properties[polymer][feat]
        return row

    df_expanded = df_expanded.apply(fill_properties, axis=1)

    return df_expanded
