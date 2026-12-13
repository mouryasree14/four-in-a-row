import pickle

def load(path="results/disagreement_0.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)
