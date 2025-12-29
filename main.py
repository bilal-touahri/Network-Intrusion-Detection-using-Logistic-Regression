from pathlib import Path

from src.config import DATA_PATH, TARGET_COL, TEST_SIZE, RANDOM_STATE
from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.train import train_logistic_regression
from src.evaluate import evaluate_model, save_confusion_matrix_plot


def main():
    print("=== Mini-projet : Détection d'intrusions réseau (Régression logistique) ===")
    print(f"Chargement du dataset depuis : {DATA_PATH}")

    df = load_dataset(str(DATA_PATH))

    print("\n--- Répartition de la variable cible (brut) ---")
    print(df[TARGET_COL].value_counts())

    # Prétraitement
    X_train, X_test, y_train, y_test, scaler = preprocess_data(
        df,
        TARGET_COL,
        TEST_SIZE,
        RANDOM_STATE
    )

    print("\n--- Après prétraitement ---")
    print("X_train shape :", X_train.shape)
    print("X_test shape  :", X_test.shape)

    # Entraînement
    print("\n--- Entraînement du modèle (Régression logistique) ---")
    model = train_logistic_regression(X_train, y_train, RANDOM_STATE)
    print("OK Modèle entraîné.")

    # Évaluation
    print("\n--- Évaluation ---")
    results = evaluate_model(model, X_test, y_test)

    print("Matrice de confusion :\n", results["confusion_matrix"])
    print(f"Accuracy  : {results['accuracy']:.4f}")
    print(f"Precision : {results['precision']:.4f}")
    print(f"Recall    : {results['recall']:.4f}")
    print(f"F1-score  : {results['f1']:.4f}")
    print("\nRapport de classification :\n", results["report"])

    # Export figure
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    cm = results["confusion_matrix"]
    save_confusion_matrix_plot(cm, str(reports_dir / "confusion_matrix.png"))
    print("✅ Image enregistrée : reports/confusion_matrix.png")


if __name__ == "__main__":
    main()
