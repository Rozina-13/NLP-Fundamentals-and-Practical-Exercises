# STEP 1: Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# STEP 2: Load the Excel Dataset
df = pd.read_excel("Large_Movie_Reviews_Sentiment_Dataset.xlsx")

print("MOVIE REVIEW DATASET")
print(df.head())
print("\nTotal Reviews:", len(df))

# STEP 3: Separate Input and Output
X = df["Review"]
y = df["Sentiment"]

# STEP 4: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# STEP 5: Convert Text into Numerical Features
vectorizer = CountVectorizer(ngram_range=(1, 2))

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

print("\nTraining Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

# STEP 6: Create and Train Naive Bayes Model
model = MultinomialNB()
model.fit(X_train, y_train)

print("\nNaive Bayes Model Training Completed!")

# STEP 7: Test the Model
y_pred = model.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("------------------------------")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# STEP 8: Predict Sentiment for New Movie Reviews
print("\nMOVIE REVIEW SENTIMENT PREDICTION")
print("--------------------------------")

while True:
    review = input("\nEnter a movie review (or type exit): ")

    if review.lower().strip() == "exit":
        print("Program Terminated!")
        break

    # Convert input into numerical features
    review_vector = vectorizer.transform([review])

    # Predict sentiment
    prediction = model.predict(review_vector)[0]

    # Calculate prediction probabilities
    probabilities = model.predict_proba(review_vector)[0]
    confidence = max(probabilities) * 100

    # Display prediction
    print("\nPREDICTION RESULT")
    print("------------------------------")
    print("Movie Review:", review)
    print("Predicted Sentiment:", prediction)
    print("Prediction Confidence:", round(confidence, 2), "%")

    if prediction == "Positive":
        print("Result: POSITIVE MOVIE REVIEW")
    else:
        print("Result: NEGATIVE MOVIE REVIEW")

    print("------------------------------")
