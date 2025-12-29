from pathlib import Path

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Chemin du dataset (fichier CSV)
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dataset.csv"

# Nom de la variable cible
TARGET_COL = "Label"

# Paramètres généraux
RANDOM_STATE = 42
TEST_SIZE = 0.2
