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

        types = {"int8": self.Xint8, "int64": self.Xint64, "float32": self.Xfloat32, "float64": self.Xfloat64}
        for key, value in types.items():
            self.train_X, self.test_X, self.train_y, self.test_y = train_test_split(
                value, self.y, test_size=0.2, random_state=1708, stratify=self.y
            )
            self.log_perf(f"train_test_split() {key}")

            self.model.fit(self.train_X[:10000].to_numpy(), self.train_y[:10000].to_numpy())
            self.log_perf(f"fit() on {key}")


benchmark = Benchmark()
benchmark.begin()


r"""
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


r"""
===== VISION RESULTS =====
>>> t_sizes=[(32,32),(64,64),(128,128),(256,256)]
>>> for t in t_sizes:
...     print(f"===== TARGET: {t} =====")
...     model = XRayModel(model_name=f"{t}", target_size=t)
...     model.train()
...     model.evaluate_folder(r"C:\Users\Admin\Documents\NUST\ICT\semester project\ML-SAS\dataset\chest_xray\test")
...     
===== TARGET: (32, 32) =====
Target size: (32, 32)
Accuracy: 77.88%
              precision    recall  f1-score   support

      NORMAL       0.97      0.42      0.59       234
   PNEUMONIA       0.74      0.99      0.85       390

    accuracy                           0.78       624
   macro avg       0.86      0.71      0.72       624
weighted avg       0.83      0.78      0.75       624

===== TARGET: (64, 64) =====
Target size: (64, 64)
Accuracy: 78.21%
              precision    recall  f1-score   support

      NORMAL       0.97      0.43      0.60       234
   PNEUMONIA       0.74      0.99      0.85       390

    accuracy                           0.78       624
   macro avg       0.86      0.71      0.72       624
weighted avg       0.83      0.78      0.76       624

===== TARGET: (128, 128) =====
Target size: (128, 128)
Accuracy: 76.44%
              precision    recall  f1-score   support

      NORMAL       0.96      0.39      0.55       234
   PNEUMONIA       0.73      0.99      0.84       390

    accuracy                           0.76       624
   macro avg       0.84      0.69      0.70       624
weighted avg       0.82      0.76      0.73       624

===== TARGET: (256, 256) =====
Target size: (256, 256)
Accuracy: 75.00%
              precision    recall  f1-score   support

      NORMAL       0.96      0.35      0.51       234
   PNEUMONIA       0.72      0.99      0.83       390

    accuracy                           0.75       624
   macro avg       0.84      0.67      0.67       624
weighted avg       0.81      0.75      0.71       624
"""
