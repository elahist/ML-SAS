# temporary file i created to check which datatype will be fastest
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import time

BASE_DIR = Path(__file__).resolve().parent.parent


class Benchmark:
    def __init__(self):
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
        self.Xint64 = df.drop(columns="diseases")
        self.Xint8 = df.drop(columns="diseases").astype("int8")
        self.Xfloat32 = df.drop(columns="diseases").astype("float32")
        self.Xfloat64 = df.drop(columns="diseases").astype("float64")

        self.y = self.diseases_data.diseases

    def begin(self, force_train=False):
        self.model = MultinomialNB()

        self.__prepare_data()
        self.log_perf("prepare_data()")

        types = {"int8": self.Xint8, "int64":self.Xint64,"float32": self.Xfloat32, "float64": self.Xfloat64}
        for key, value in types.items():
            self.train_X, self.test_X, self.train_y, self.test_y = train_test_split(
                value, self.y, test_size=0.2, random_state=1708, stratify=self.y
            )
            self.log_perf(f"train_test_split() {key}")
            
            self.model.fit(self.train_X[:10000].to_numpy(), self.train_y[:10000].to_numpy())
            self.log_perf(f"fit() on {key}")

benchmark = Benchmark()
benchmark.begin()


"""
# === RESULTS ===
(.venv) PS C:\\Users\\Admin\\Documents\\NUST\\ICT\\semester project\\ML-SAS\\model> python -i benchmark.py
prepare_data() took 3.719 sec
train_test_split() int8 took 0.294 sec
fit() on int8 took 37.563 sec
train_test_split() int64 took 0.472 sec
fit() on int64 took 12.599 sec
train_test_split() float32 took 0.383 sec
fit() on float32 took 0.355 sec
train_test_split() float64 took 0.611 sec
fit() on float64 took 0.259 sec
Ctrl click to launch VS Code Native REPL (https://aka.ms/python-native-repl)
>>> types = {"int8": benchmark.Xint8, "int64": benchmark.Xint64, "float32": benchmark.Xfloat32, "float64": benchmark.Xfloat64}
>>> for key, value in types.items():
...     print(key, value.memory_usage().sum())
...     
int8 72922465
int64 572772816
float32 287144044
float64 572772816
"""