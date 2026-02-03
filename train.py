import json
import nltk
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('punkt')

with open("intents.json") as file:
    data = json.load(file)

patterns = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        labels.append(intent["tag"])

vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(patterns)

model = LogisticRegression()
model.fit(x, labels)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Chatbot model trained successfully!")
