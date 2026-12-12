import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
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
        # HUUUUGE MEMORY OPTIMIZATION LMAOO via int64 -> float32 check my notes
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

        self.model.fit(self.train_X.to_numpy(), self.train_y.to_numpy())
        self.log_perf("fit()")

        self.save_model()

    def __model_exists(self):
        if self.model_path.exists() and self.model_path.is_file():
            return True
        return False

    def save_model(self, compress=3):
        joblib.dump(
            {
                "model": self.model,
                "symptoms": self.symptoms,
            },
            self.model_path,
            compress=compress,
        )

    def load_model(self):
        loaded_artifact = joblib.load(self.model_path)
        self.model = loaded_artifact["model"]
        self.symptoms = loaded_artifact["symptoms"]


model = Model()
model.train()
