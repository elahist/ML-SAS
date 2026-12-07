import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("dataset/Final_Augmented_dataset_Diseases_and_Symptoms.csv")
train_X, test_X, train_y, test_y = train_test_split(
    df[(c for c in df.columns if c != "diseases")],
    df.diseases,
    test_size=0.2,
    random_state=42,
)

model = MultinomialNB()
# model.set_callbacks(ProgressBar())

model.fit(train_X, train_y)

# accuracy: 0.8363198283018486
print(f"accuracy: {model.score(test_X, test_y)}")
