author: Ehtisham Elahi

when: 1am, 8th Dec 2026

## why i chose naive bayes

i am settling on multimonialNB because of the [dataset](../dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv) i have available; a tabulated data of type text. i only want the model to throw out top 5 relevant diseases. "naive" because it treats language as a bag of random words i.e failing to consider to relationship/continuity between words/samples. however given the quality of my curre data, and what i have available, i think this should suffice.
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

1
https://www.geeksforgeeks.org/machine-learning/multinomial-naive-bayes/

2
https://scikit-learn.org/stable/modules/naive_bayes.html
On the flip side, although naive Bayes is known as a decent classifier, it is known to be a bad estimator, so the probability outputs from predict_proba are not to be taken too seriously.
