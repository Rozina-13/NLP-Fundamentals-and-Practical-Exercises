# STEP 1: Import required libraries
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# STEP 2: Create the dataset
data = {
    "Message": [
        "Congratulations! You won a free iPhone",
        "Claim your cash prize now",
        "Click here to receive your free reward",
        "You have won a lottery",
        "Get a free gift today",
        "Exclusive offer claim now",
        "Win cash by clicking this link",
        "Urgent! Claim your free voucher",
        "Earn money quickly from home",
        "Congratulations! You are our lucky winner",
        "Are you coming to college today",
        "Please send me the assignment",
        "Let us meet tomorrow morning",
        "Happy birthday my friend",
        "Can you call me later",
        "What time is the meeting",
        "I am going to the library",
        "Please bring your notebook",
        "Did you complete your homework",
        "See you at college tomorrow"
    ],
    "Label": ["Spam"] * 10 + ["Ham"] * 10
}

df = pd.DataFrame(data)

print("SMS DATASET")
print(df)

# STEP 3: Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

df["Message"] = df["Message"].apply(preprocess)

# STEP 4: Separate input and output
X = df["Message"]
y = df["Label"]

# STEP 5: Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# STEP 6: TF-IDF vectorization
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# STEP 7: Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED")

# STEP 8: Model evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("------------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# STEP 9: Predict new SMS messages
while True:
    message = input("\nEnter an SMS message (or type exit): ")

    if message.lower().strip() == "exit":
        print("Program Terminated!")
        break

    # Preprocess the message
    processed_message = preprocess(message)

    # Convert into numerical features
    message_vector = vectorizer.transform([processed_message])

    # Predict category
    prediction = model.predict(message_vector)[0]

    # Calculate prediction probability
    probabilities = model.predict_proba(message_vector)[0]
    confidence = max(probabilities) * 100

    # Display results
    print("\nPREDICTION RESULT")
    print("------------------------------")
    print("Message:", message)
    print("Predicted Category:", prediction)
    print("Prediction Confidence:", round(confidence, 2), "%")

    if prediction == "Spam":
        print("Result: SPAM MESSAGE")
    else:
        print("Result: NOT A SPAM MESSAGE")
