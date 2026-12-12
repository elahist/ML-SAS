import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import top_k_accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB
import time

BASE_DIR = Path(__file__).resolve().parent.parent


class Model:
    def __init__(self, model_name="Memoosa_.joblib"):
        self.model_name = model_name
        self.model_path = BASE_DIR / "model" / model_name
        self.data_path = BASE_DIR / "dataset" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
        self.model = None
        self.start_time = time.perf_counter()

    def __click_time(self):
        elapsed = time.perf_counter() - self.start_time
        self.start_time = time.perf_counter()
        return elapsed

    def log_perf(self, func):
        print(f"{func} took {(self.__click_time()):.3f} sec")

    def __prepare_data(self):
        df = pd.read_csv(self.data_path).drop_duplicates()
        counts = df["diseases"].value_counts()
        df = df[df.diseases.isin(counts[counts >= 5].index)]
        self.diseases_data = df
        # HUUUUGE MEMORY OPTIMIZATION LMAOO via int64 -> float32 check readme
        self.X = df.drop(columns="diseases").astype("float32")
        self.symptoms = list(self.X)
        self.y = self.diseases_data.diseases

    def train(self, force_train=False):
        if self.__model_exists() and not force_train:
            return self.load_model()

        self.model = MultinomialNB()

        self.__prepare_data()
        self.log_perf("prepare_data()")

        self.train_X, self.test_X, self.train_y, self.test_y = train_test_split(
            self.X, self.y, test_size=0.2, random_state=1708, stratify=self.y
        )
        self.log_perf("train_test_split()")

        self.model.fit(self.train_X, self.train_y)
        self.log_perf("fit()")

        self.evaluate()
        self.log_perf("evaluate()")

        self.save_model()

    def compute_top_k_accuracy(self):
        y_proba = self.model.predict_proba(self.test_X)
        self.top_k_accuracy = top_k_accuracy_score(self.test_y, y_proba, k=3, labels=self.model.classes_)
        return self.top_k_accuracy

    def compute_score(self):
        self.score = self.model.score(self.test_X, self.test_y)
        return self.score

    def compute_classification_report(self):
        y_pred = self.model.predict(self.test_X)
        self.classification_report = classification_report(self.test_y, y_pred, zero_division=0)
        return self.classification_report

    def evaluate(self):
        self.compute_top_k_accuracy()
        self.compute_score()
        self.compute_classification_report()

    def predict(self, symptoms):
        if not symptoms:
            print("Enter at least one symptom")
            return None
        
        if set(symptoms) - set(self.symptoms):
            print("Unknown symptom was given")
            return None

        symptoms = pd.DataFrame([[int(symptom in symptoms) for symptom in self.symptoms]], columns=self.symptoms)

        probs = self.model.predict_proba(symptoms)
        top3_index = np.argsort(-probs, axis=1)[:, :3]
        top3_diseases = self.model.classes_[top3_index]
        top3_probs = np.take_along_axis(probs, top3_index, axis=1)
        return list(zip(top3_diseases[0], top3_probs[0]))

    def __model_exists(self):
        if self.model_path.exists() and self.model_path.is_file():
            return True
        return False

    def save_model(self, compress=3):
        joblib.dump(
            {
                "model": self.model,
                "symptoms": self.symptoms,
                "score": self.score,
                "top_k_accuracy": self.top_k_accuracy,
                "classification_report": self.classification_report,
            },
            self.model_path,
            compress=compress,
        )

    def load_model(self):
        loaded_artifact = joblib.load(self.model_path)
        self.model = loaded_artifact["model"]
        self.symptoms = loaded_artifact["symptoms"]
        self.score = loaded_artifact["score"]
        self.top_k_accuracy = loaded_artifact["top_k_accuracy"]
        self.classification_report = loaded_artifact["classification_report"]


model = Model()
model.train()
