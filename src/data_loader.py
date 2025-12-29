import pandas as pd


def load_dataset(csv_path: str) -> pd.DataFrame:
    # Charger le dataset depuis un fichier CSV
    df = pd.read_csv(csv_path)

    # Nettoyer les noms des colonnes
    df.columns = [c.strip() for c in df.columns]

    return df