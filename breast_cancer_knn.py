from sklearn import datasets
from sklearn.model_selection import train_test_split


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

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)


if __name__ == "__main__":
    main()