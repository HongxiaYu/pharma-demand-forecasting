import pickle
def load_model():
    with open("output/model.pkl", "rb") as f:
        model = pickle.load(f)
    return model