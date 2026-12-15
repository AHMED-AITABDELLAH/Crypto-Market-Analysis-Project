"""
Pipeline de features partagé. Ta table Gold contient déjà les indicateurs :
ce module ne fait que SÉLECTIONNER les colonnes stationnaires.
"""
from ml.config import FEATURE_COLUMNS


def build_X(df) -> "pd.DataFrame":
    """Matrice de features (une ligne = une minute, une colonne = un signal)."""
    return df[FEATURE_COLUMNS]