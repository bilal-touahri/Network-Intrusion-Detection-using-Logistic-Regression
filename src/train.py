from sklearn.linear_model import LogisticRegression


def train_logistic_regression(X_train, y_train, random_state: int):
    # Création du modèle de régression logistique
    model = LogisticRegression(
        max_iter=2000,
        random_state=random_state
    )

    # Entraînement du modèle
    model.fit(X_train, y_train)

    return model
