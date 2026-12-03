import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# function used to generate non-IID data for clients
def makeData(n=6000, d=20):
    wT = rng.normal(size=d) # formula behind label generation; this is what the model is trying to figure out
    X = rng.normal(size=(n, d)) # sample features
    y = (X @ wT + 0.5 * rng.normal(size=n) > 0).astype(float) # sample labels
    return X, y

# function used to partition the data into slices for each client
# each client gets 2 slices of data that has been sorted, so the distribution is purposely unfair (non-IID)
def partition_non_iid(X, y, n_clients=10):
    sortedLabels = np.argsort(y)
    slices = np.array_split(sortedLabels, n_clients * 2)
    rng.shuffle(slices)
    return [
        (X[np.concatenate(slices[2 * k : 2 * k + 2])], y[np.concatenate(slices[2 * k : 2 * k + 2])])
        for k in range(n_clients)
    ]

# sigmoid function, used in logistic regression to map outputs to probabilities between 0 and 1
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# accuracy function; uses the sigmoid function to make guesses and then returns the fraction of guesses that were correct
def accuracy(w, X, y):
    return np.mean((sigmoid(X @ w) > 0.5) == y)

# loss function to calculate distance between predicted probablilities and actuall labels. Uses Binary Cross-Entropy
def loss(w, X, y):
    p = np.clip(sigmoid(X @ w), 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

# function for plotting the percentage of class one data in each client's dataset
def plot_client_distribution(clients):
    proportions = [y.mean() for X, y in clients]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(range(len(clients)), proportions)

    plt.bar_label(bars, fmt="%.2f", padding=3)

    plt.ylim(0, 1.1)
    plt.xlabel("Client")
    plt.ylabel("Fraction of Class 1 (True) Data")
    plt.title("Non-IID Data Distribution Across Clients")
    plt.xticks(range(len(clients)))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

# function for plotting how accuracy and loss change as the rounds progress 
def plot_training(history, central_acc=None):
    rounds = range(1, len(history["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy
    axes[0].plot(rounds, history["accuracy"], marker="o",
                 label="FedAvg")

    if central_acc is not None:
        axes[0].axhline(central_acc, linestyle="--",
                       label="Centralized Final Acc")

    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Communication Round")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(rounds, history["loss"], marker="o")

    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Communication Round")
    axes[1].set_ylabel("Binary Cross-Entropy")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()

# local training function; this is what each sampled client does during a round
def clientUpdate(wg, X, y, epochs=5, lr=0.1, batch_size=32):
    w = wg.copy()
    n = len(y)
    # loop for n epochs, shuffle the data, and then do mini-batch gradient descent
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = idx[start : start + batch_size]
            grad = X[b].T @ (sigmoid(X[b] @ w) - y[b]) / len(b)
            w -= lr * grad
    return w

# server-side function that puts everything together; this is where the results of local training are averaged to update the global model
def fedAvg(clients, X_test, y_test, rounds=30, frac=0.5, **local_kwargs):
    d = clients[0][0].shape[1]
    w_global = np.zeros(d)

    history = {
        "accuracy": [],
        "loss": [],
        "selected_clients": []
    }

    for r in range(rounds):
        m = max(1, int(frac * len(clients)))
        chosen = rng.choice(len(clients), size=m, replace=False)

        updates, sizes = [], []
        for k in chosen:
            Xk, yk = clients[k]
            updates.append(clientUpdate(w_global, Xk, yk, **local_kwargs))
            sizes.append(len(yk))

        # w_{t+1} = sum_k (n_k / n) * w_k
        sizes = np.array(sizes, dtype=float)
        w_global = np.average(np.stack(updates), axis=0, weights=sizes)

        acc = accuracy(w_global, X_test, y_test)
        current_loss = loss(w_global, X_test, y_test)

        history["accuracy"].append(acc)
        history["loss"].append(current_loss)
        history["selected_clients"].append(chosen.tolist())

        print(f"round {r + 1:2d} | clients {sorted(chosen.tolist())} | test acc {acc:.3f} | Loss: {current_loss:.4f}")
    return w_global, history



if __name__ == "__main__":
    X, y = makeData()
    X_train, y_train, X_test, y_test = X[:5000], y[:5000], X[5000:], y[5000:]
    clients = partition_non_iid(X_train, y_train, n_clients=10)

    print("Client label balance (fraction of class 1):",
          [round(float(c[1].mean()), 2) for c in clients])

    plot_client_distribution(clients)

    w_fed, history = fedAvg(clients, X_test, y_test, rounds=30, frac=0.5, epochs=5, lr=0.1)

    # Centralized baseline for comparison (same total local epochs worth of training)
    w_central = clientUpdate(np.zeros(X.shape[1]), X_train, y_train, epochs=75, lr=0.1)

    central_acc = accuracy(w_central, X_test, y_test)

    print(f"\nFedAvg test acc:      {accuracy(w_fed, X_test, y_test):.3f}")
    print(f"Centralized test acc: {accuracy(w_central, X_test, y_test):.3f}")

    plot_training(history, central_acc)