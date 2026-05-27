from sklearn import datasets, metrics
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def main():
    cancer = datasets.load_breast_cancer()

    X = cancer.data
    y = cancer.target

    print("Dataset: Breast Cancer Wisconsin Dataset")
    print("Data shape:", X.shape)
    print("Target names:", cancer.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=4
    )

    print("\nX_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    knn = KNeighborsClassifier(n_neighbors=6)
    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    score = metrics.accuracy_score(y_test, y_pred)

    print("\nModel: KNeighborsClassifier")
    print("Accuracy:", score)

    print("\nFirst 10 predictions:")
    print(y_pred[:10])

    print("\nFirst 10 actual labels:")
    print(y_test[:10])


if __name__ == "__main__":
    main()