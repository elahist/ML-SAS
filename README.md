author: Ehtisham Elahi

when: 1am, 8th Dec 2026

## brief intro

the demo is available here: https://ml-sas.streamlit.app/. the app consists of two sections: symptom-based disease predictor, and x-ray classifier. each section depends on a separate model found in `model/` folder. the models work independently. [streamlit.io](https://streamlit.io/) is being used as a UI library and also as a hosting platform. key python libraries being used are: numpy, pandas, scikit-learn, joblib, and opencv. major hurdles faced were optimization issued which ive discussed in detail below. the guesses are only as accurate as training data. this is a college project, please seek professional's opinion

## why i chose naive bayes

i am settling on multimonialNB because of the [dataset]() i have available; a tabulated data of type text. i only want the model to throw out top 5 relevant diseases. "naive" because it treats language as a bag of random words i.e failing to consider to relationship/continuity between words/samples. however given the quality of my curre data, and what i have available, i think this should suffice.
taking a look at our data might make u think, why not random forest? well it has to do with the sheer amount of data we are dealing with, regressors like decision tree or random forests would take up way too much memory and training time while giving inferior predictions.

## crazy optimization

achieved 83% accuracy in the first test on the model, will use techniques such as cross validation, topk_score, to get better results

while experimenting with dataset, i found out that the datatype used to store 1s and 0s is `int64`.. very inefficient, it led to the following results:

```py
FIT TIME: 513 seconds
>>> model.X.memory_usage().sum()
np.int64(572772816)
```

however this was when model was fitted on all rows.

so i ran a new benchmarks on int8, int64, float32, and float64 and fit only on 10000 rows to save time. i ended up with following data:

| Data Type | `train_test_split()` (sec) | `fit()` (sec) | Memory Usage (bytes) | Memory Usage (MB) |
| --------- | -------------------------- | ------------- | -------------------- | ----------------- |
| `int8`    | 0.294                      | 37.563        | 72,922,465           | 69.55             |
| `int64`   | 0.472                      | 12.599        | 572,772,816          | 546.22            |
| `float32` | 0.383                      | 0.355         | 287,144,044          | 273.84            |
| `float64` | 0.611                      | 0.259         | 572,772,816          | 546.22            |

now its obvious `float64` is fastest however it also uses 2x the memory of `float32`. therefore `float32` seems to be the best pick. i will proceed with that.

then i trained the model again on `float32` and i was shocked to get the following results:

```py
FIT TIME: 4.94 seconds
>>> model.X.memory_usage().sum()
np.int64(287144044)
```

WE GOT A 103x SPEED BOOST!!!! INSPECTING THE DATASET PAID OFF.

## SAD truth (?)

after optimizing training speed i moved on to model's evaluation, basically testing how good this clanker is. i got a `score` of 0.8102, and `top_k_accuracy` of 0.9345. howeverrrrr it is only when i ran `classification_report` that i found something interesting:

| disease                               | precision | recall | f1-score | support |
| ------------------------------------- | --------- | ------ | -------- | ------- |
| post-traumatic stress disorder (ptsd) | 0.0       | 0.0    | 0.0      | 98      |
| bladder disorder                      | 0.0       | 0.0    | 0.0      | 61      |
| diabetic retinopathy                  | 0.0       | 0.0    | 0.0      | 59      |

basically out of 98 ptsd patients, the model got ZERO of them right. so i decided to dig a bit deeper.

```py
# i selected patients with ptsd
g = model.test_y == "post-traumatic stress disorder (ptsd)"
# then i generated predictions on those patients
p = model.model.predict(model.test_X[g])
# value counts
pd.Series(x).value_counts()
```

this is what i got:

| Category             | Count |
| -------------------- | ----- |
| Marijuana abuse      | 45    |
| Personality disorder | 22    |
| Psychotic disorder   | 18    |
| Depression           | 8     |
| Schizophrenia        | 3     |
| Bipolar disorder     | 1     |
| Neurosis             | 1     |

apparently the model is confusing ptsd with other mental health conditions, "naive" in NB really stands out here. if i were to guess, i'd say it's just leaning towards more common diseases. the same pattern was found in bladder disorder: cystitis, urinary tract infection, bph and diabetic retinopathy: dry eye, cornea infection, macular degenration.

also gotta implement openCV this week.

## X-RAY classifier

i found an [x-ray dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on kaggle and implemneted a `RandomForestClassifier` (RFC). the dataset contains 5216 samples for training. first of all i resized images to a target size of 64x64 which used `uint8` dtype and 21MB memory.

```py
>>> model.train(True)
prepare_data() took 64.994 sec
train_test_split() took 0.016 sec
fit() took 12.904 sec
evaluate() took 0.117 sec
>>> model.accuracy
0.9578544061302682
>>> print(model.classification_report)
              precision    recall  f1-score   support
      NORMAL       0.96      0.88      0.91       268
   PNEUMONIA       0.96      0.99      0.97       776
    accuracy                           0.96      1044
   macro avg       0.96      0.93      0.94      1044
weighted avg       0.96      0.96      0.96      1044

```

however when i tested the model from `val/` samples, i only got an accuracy of 68.75% consequently, i started running benchmark on different target sizes:

```py
>>> t_sizes=[(32,32),(64,64),(128,128),(256,256)]
>>> for t in t_sizes:
...     print(f"===== TARGET: {t} =====")
...     model = XRayModel(model_name=f"{t}", target_size=t)
...     model.train()
...     model.evaluate_folder(r"C:\Users\Admin\Documents\NUST\ICT\semester project\ML-SAS\dataset\chest_xray\test")
```

| Target Size | Accuracy | Class     | Precision | Recall | F1-Score | Support |
| :---------: | :------: | :-------- | :-------: | :----: | :------: | ------: |
|  (32, 32)   |  77.88%  | NORMAL    |   0.97    |  0.42  |   0.59   |     234 |
|  (32, 32)   |  77.88%  | PNEUMONIA |   0.74    |  0.99  |   0.85   |     390 |
|  (64, 64)   |  78.21%  | NORMAL    |   0.97    |  0.43  |   0.60   |     234 |
|  (64, 64)   |  78.21%  | PNEUMONIA |   0.74    |  0.99  |   0.85   |     390 |
| (128, 128)  |  76.44%  | NORMAL    |   0.96    |  0.39  |   0.55   |     234 |
| (128, 128)  |  76.44%  | PNEUMONIA |   0.73    |  0.99  |   0.84   |     390 |
| (256, 256)  |  75.00%  | NORMAL    |   0.96    |  0.35  |   0.51   |     234 |
| (256, 256)  |  75.00%  | PNEUMONIA |   0.72    |  0.99  |   0.83   |     390 |

RFC suffers from the [curse of dimensionality](https://en.wikipedia.org/wiki/Curse_of_dimensionality). at 256x256 we have ~65K columns for only ~5K training rows, as a result we can see that the model performs best at 64x64. howeverrrrrr ☝️🤓 if we inspect our labels:

```py
np.unique(model.y, return_counts=True)
(array(['NORMAL', 'PNEUMONIA'], dtype='<U9'), array([1341, 3875]))
```

it is seen that `PNEUMONIA` has 3x as many images as `NORMAL` resulting in a severe class bias. therefore the logical thing to do was to set `class_weight="balanced"` in RFC. i re-ran the benchmarks and got the following results:

| Target Size | Accuracy | Class     | Precision | Recall | F1-Score | Support |
| :---------: | :------: | :-------- | :-------: | :----: | :------: | ------: |
|  (32, 32)   |  81.57%  | NORMAL    |   0.95    |  0.53  |   0.68   |     234 |
|  (32, 32)   |  81.57%  | PNEUMONIA |   0.78    |  0.98  |   0.87   |     390 |
|  (64, 64)   |  81.89%  | NORMAL    |   0.94    |  0.55  |   0.70   |     234 |
|  (64, 64)   |  81.89%  | PNEUMONIA |   0.78    |  0.98  |   0.87   |     390 |
| (128, 128)  |  81.25%  | NORMAL    |   0.94    |  0.53  |   0.68   |     234 |
| (128, 128)  |  81.25%  | PNEUMONIA |   0.78    |  0.98  |   0.87   |     390 |
| (256, 256)  |  80.29%  | NORMAL    |   0.95    |  0.50  |   0.66   |     234 |
| (256, 256)  |  80.29%  | PNEUMONIA |   0.77    |  0.98  |   0.86   |     390 |

just like before 64x64 is the optimal target size, however we have managed to improve our `NORMAL` detection from 43% to 55% and bump our accuracy by 3.68 points. concluding, class imbalance was a major oversight in our previous benchmark and we have managed to improve the model significantly.

## downloads:

1. [Disease-Symptom Dataset by Dhivyesh R K](https://www.kaggle.com/datasets/dhivyeshrk/diseases-and-symptoms-dataset)
2. [Chest X-Ray Images (Pneumonia) by Paul Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## setup & requirements

need `python 3.14.7` and `pip 26.2.1` installed. follow steps below to set it up on windows:

```bash
git clone https://github.com/elahist/ML-SAS.git
cd ML-SAS
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir dataset
```

optional: if you want to re-train the model, download the datasets above and extract them inside the `dataset/` folder. make sure they're in folder's root. then delete `.joblib` files inside `model/` to train again.

orrrr you can simply run the app using:

```bash
streamlit run app.py
```

## references:

1. https://www.geeksforgeeks.org/machine-learning/multinomial-naive-bayes/
2. https://scikit-learn.org/stable/modules/naive_bayes.html
3. https://www.kaggle.com/learn/intro-to-machine-learning
4. https://www.kaggle.com/learn/pandas
5. https://www.ibm.com/think/topics/random-forest
6. https://abookishwolf.medium.com/dealing-with-class-imbalance-in-a-random-forest-classifier-e97c406f693d

## remember

Although naive Bayes is known as a decent classifier, it is known to be a bad estimator, so the probability outputs from predict_proba are not to be taken too seriously. Live a long, healthy, and happy life :)

This project is licensed under [GNU GPL Version 3](LICENSE).
