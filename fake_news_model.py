import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")


fake["label"] = 0
real["label"] = 1


fake = fake.sample(10000, random_state=42)
real = real.sample(10000, random_state=42)


df = pd.concat([fake, real])


df = df.dropna()


df["content"] = df["title"] + " " + df["text"]


df = df[["content", "label"]]


df = df.sample(frac=1, random_state=42).reset_index(drop=True)


vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["content"])
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = MultinomialNB()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)



def predict_news(text):
    x = vectorizer.transform([text])
    prediction = model.predict(x)[0]
    confidence = model.predict_proba(x)[0].max()
    return prediction, confidence