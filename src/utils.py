import joblib


def save_artifact(obj, path: str):
    # Sauvegarde un objet (modèle, scaler...) avec joblib
    joblib.dump(obj, path)


def load_artifact(path: str):
    # Charge un objet sauvegardé avec joblib
    return joblib.load(path)
