author: Ehtisham Elahi

when: 1am, 8th Dec 2026

i am settling on multimonialNB because of the [dataset](../dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv) i have available; a distrbuted data of type text. i only want the model to throw out top 5 relevant diseases. "naive" because it treats language as a bag of random words i.e failing to consider to relationship/continuity between words/samples. however given the quality of my curre data, and what i have available, i think this should suffice.
taking a look at our data might make u think, why not random forest? well it has to do with the sheer amount of data we are dealing with, regressors like decision tree or random forests would take up way too much memory and training time while giving inferior predictions.

achieved 83% accuracy in the first test on the model, will use techniques such as cross validation, topk_score, to get better results

while experimenting with dataset, i found out that the datatype used to store simple 1s and 0s is `int64`.. very poor
this led to the following results:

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

also gotta implement openCV this week.

1
https://www.geeksforgeeks.org/machine-learning/multinomial-naive-bayes/

2
https://scikit-learn.org/stable/modules/naive_bayes.html
On the flip side, although naive Bayes is known as a decent classifier, it is known to be a bad estimator, so the probability outputs from predict_proba are not to be taken too seriously.
