import json
import random
import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

with open("intents.json") as file:
    intents = json.load(file)

print("Chatbot is running! (type 'quit' to stop)")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    vector = vectorizer.transform([user_input])
    tag = model.predict(vector)[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            print("Bot:", random.choice(intent["responses"]))
