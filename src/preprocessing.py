import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df: pd.DataFrame, target_col: str, test_size: float, random_state: int):
    # Copier le dataframe pour éviter toute modification directe
    df = df.copy()

    # Encodage binaire de la variable cible
    df[target_col] = df[target_col].apply(lambda x: 0 if x == "BENIGN" else 1)

    # Séparer les variables explicatives et la cible
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Remplacer les valeurs infinies par NaN
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Remplir les valeurs manquantes par la moyenne
    X.fillna(X.mean(), inplace=True)

    # Séparation en données d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Normalisation des données
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler