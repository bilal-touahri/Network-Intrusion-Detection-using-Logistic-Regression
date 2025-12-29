from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


def evaluate_model(model, X_test, y_test):
    # Prédiction sur les données de test
    y_pred = model.predict(X_test)

    # Calcul des métriques
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)

    return {
        "confusion_matrix": cm,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "report": report,
    }


def save_confusion_matrix_plot(cm, out_path: str):
    # Sauvegarde de la matrice de confusion sous forme d'image
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Attack"]
    )
    disp.plot(values_format="d")
    plt.title("Matrice de confusion - Régression logistique")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
