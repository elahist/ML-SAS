from pathlib import Path
import cv2
import joblib
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent


class XRayModel:
    def __init__(
        self,
        model_name="Diana_.joblib",
        target_size=(64, 64),
    ):
        self.model_name = model_name
        self.model_path = BASE_DIR / "model" / model_name
        self.data_path = BASE_DIR / "dataset" / "chest_xray"
        self.model = None
        self.start_time = time.perf_counter()
        self.target_size = target_size

    def __click_time(self):
        elapsed = time.perf_counter() - self.start_time
        self.start_time = time.perf_counter()
        return elapsed

    def log_perf(self, func):
        print(f"{func} took {(self.__click_time()):.3f} sec")

    def __process_image(
        self,
        file_path,
    ):
        if hasattr(file_path, "getvalue"):
            file_bytes = np.frombuffer(file_path.getvalue(), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(file_path))
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        return img.reshape(-1)

    def __prepare_data(self, extension=".jpeg"):
        X = []
        y = []
        for folder in (self.data_path / "train").iterdir():
            if not folder.is_dir():
                continue

            for file_path in folder.iterdir():
                if file_path.suffix.lower() == extension:
                    img = self.__process_image(file_path)
                    if img is None:
                        continue
                    X.append(img)
                    y.append(file_path.parent.name)
        self.X = np.array(X)
        self.y = np.array(y)

    def train(self, force_prepare=False, force_train=False):
        if self.__model_exists() and not force_train and not force_prepare:
            return self.load_model()

        self.__prepare_data()
        self.log_perf("prepare_data()")

        self.model = RandomForestClassifier(n_estimators=100, random_state=1108, n_jobs=-1, class_weight="balanced")

        self.train_X, self.test_X, self.train_y, self.test_y = train_test_split(
            self.X, self.y, test_size=0.2, random_state=1508, stratify=self.y
        )
        self.log_perf("train_test_split()")

        self.model.fit(self.train_X, self.train_y)
        self.log_perf("fit()")

        self.evaluate()
        self.log_perf("evaluate()")

        self.save_model()

    def compute_accuracy(self):
        y_pred = self.model.predict(self.test_X)
        self.accuracy = accuracy_score(self.test_y, y_pred)
        return self.accuracy

    def compute_classification_report(self):
        y_pred = self.model.predict(self.test_X)
        self.classification_report = classification_report(self.test_y, y_pred)
        return self.classification_report

    def evaluate(self):
        self.compute_accuracy()
        self.compute_classification_report()

    def evaluate_folder(self, eval_dir, extension=".jpeg"):
        file_paths = []
        y_true = []
        for folder in Path(eval_dir).iterdir():
            if not folder.is_dir():
                continue
            for image_path in folder.iterdir():
                if image_path.suffix.lower() == extension:
                    file_paths.append(image_path)
                    y_true.append(folder.name)
        predictions = self.predict(file_paths)
        y_pred = [max(pred, key=pred.get) for pred in predictions]
        acc = accuracy_score(y_true, y_pred)
        cr = classification_report(y_true, y_pred)
        print(f"Target size: {self.target_size}")
        print(f"Accuracy: {acc:.2%}")
        print(cr)

    def predict(self, file_paths):
        processed = []
        for file in file_paths:
            features = self.__process_image(file)
            if features is None:
                print(f"Failed to read file {file}")
                return None
            processed.append(features)
        probs = self.model.predict_proba(np.array(processed))
        return [dict(zip(self.model.classes_, row)) for row in probs]

    def __model_exists(self):
        if self.model_path.exists() and self.model_path.is_file():
            return True
        return False

    def save_model(self, compress=3):
        joblib.dump(
            {
                "model": self.model,
                "X": self.X,
                "y": self.y,
                "target_size": self.target_size,
                "accuracy": self.accuracy,
                "classification_report": self.classification_report,
            },
            self.model_path,
            compress=compress,
        )

    def load_model(self):
        loaded_artifact = joblib.load(self.model_path)
        self.model = loaded_artifact["model"]
        self.X = loaded_artifact["X"]
        self.y = loaded_artifact["y"]
        self.target_size = loaded_artifact["target_size"]
        self.accuracy = loaded_artifact["accuracy"]
        self.classification_report = loaded_artifact["classification_report"]


# model = XRayModel()
# model.train()
