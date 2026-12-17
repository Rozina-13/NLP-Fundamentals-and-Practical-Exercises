import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomailNB

rules={
    "Sports":["cricket", "football", "player", "match"],
    "Technology":["python", "computer", "software", "ai"],
    "Education":["student", "teacher", "college", "exam"],
    "Entertainment":["movie", "music", "actor", "song"],
}
def rule_based_classifier(text):
    words=text.lower().split()
    for category,keywords in rules.items():
        for keywords in keywords:
            return category,keyword
    return "unknown", "No Keywords Matched"

data={
    "text":[
        "India won the cricket match",
        "Football team played well",
        "The player scored a goal",
        "Python is programmming language",
        "AI is growing",
        "Computer software is developing",
        "Students are preparing for exam",
        "Teachers explain the lessons",
    ],
    "category:"[
    "Sports","Sports","Sports",
    "Technology","Technology","Technology",
    "Education","Education","Education",
    "Entertainment","Entertainment","Entertainment"
    ]
}
df=pd.DataFrame(data)

vectorizer=CountVectorizer()
x=vectorizer.fit_transform(df["text"])
y=df["category"]
model=MultinomialNB()
model.fit(x,y)

print("\n TEXT CLASSIFICATION SYSTEM")
print("="*50)
test_text=input("Enter a sentence:")

rule_prediction,matched_keyword=rule_based_classifier(test_text)

test_vector=vectorizer.transform([test_text])
ml_prediction=model.predict(test_vector)[0]

probabilities=model.predict_proba(test_vector)[0]
confidence=max(probabilities)*100

print("\n ==============PREDICTION RESULT=================")
print("\n 1. RULE-BASED APPROACH")
print("Matched Keyword:", matched_keyword)
print("Predicted Category:", rule_prediction)
print("\n 2. MACHINE LEARNING APPROACH")
print("Predicted Category:",ml_prediction)
print("Prediction Confidence:", round(confidence,2),"%")

print("\n =======COMPARISION=======")
if rule_prediciton==ml_prediction:
    print("Both Approach Predicted:",ml_prediction)
else:
    print("Rule-Based Prediction:", rule_prediciton)
    print("Machine Learning Prediction:",ml_prediction)
    print("\n The Two Approaches Produced Different Results.")
    print("\n =================")
