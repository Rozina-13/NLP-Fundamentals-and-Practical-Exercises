# STEP 1: IMPORT LIBRARIES
import pandas as pd
import re
from collections import Counter

# STEP 2: LOAD THE DATASET
df = pd.read_csv("ngram_training_dataset.csv")

print("DATASET LOADED SUCCESSFULLY")
print("Total Sentences:", len(df))

# STEP 3: TEXT PREPROCESSING
tokenized_sentences = []

for sentence in df["sentence"]:
    # Convert to lowercase
    sentence = sentence.lower()

    # Tokenization
    words = re.findall(r'\b\w+\b', sentence)
    tokenized_sentences.append(words)

print("\nTEXT PREPROCESSING COMPLETED")

# STEP 4: GENERATE N-GRAMS
unigrams = []
bigrams = []
trigrams = []

for words in tokenized_sentences:

    # Generate Unigrams
    unigrams.extend(words)

    # Generate Bigrams
    for i in range(len(words) - 1):
        bigrams.append(
            (words[i], words[i + 1])
        )

    # Generate Trigrams
    for i in range(len(words) - 2):
        trigrams.append(
            (words[i], words[i + 1], words[i + 2])
        )

print("\nN-GRAM GENERATION COMPLETED")

# STEP 5: CALCULATE FREQUENCIES
unigram_freq = Counter(unigrams)
bigram_freq = Counter(bigrams)
trigram_freq = Counter(trigrams)

# DISPLAY FREQUENCIES
print("\nTOP 10 UNIGRAMS")

for word, count in unigram_freq.most_common(10):
    print(word, ":", count)

print("\nTOP 10 BIGRAMS")

for gram, count in bigram_freq.most_common(10):
    print(gram, ":", count)

print("\nTOP 10 TRIGRAMS")

for gram, count in trigram_freq.most_common(10):
    print(gram, ":", count)

# STEP 6: NEXT WORD PREDICTION FUNCTION
def predict_next_word(input_sentence, n):

    # Preprocess input sentence
    words = re.findall(r'\b\w+\b', input_sentence.lower())

    # Check input length
    if len(words) < n - 1:
        print("\nPlease enter more words.")
        return

    # Select N-gram context
    if n == 2:
        # Bigram: Previous one word
        context = tuple(words[-1:])
        frequency = bigram_freq

    elif n == 3:
        # Trigram: Previous two words
        context = tuple(words[-2:])
        frequency = trigram_freq

    else:
        print("Invalid N-gram model")
        return

    # Find possible next words
    candidates = {}

    for gram, count in frequency.items():
        if gram[:-1] == context:
            next_word = gram[-1]
            candidates[next_word] = count

    # Check matching sequence
    if not candidates:
        print("\nNo matching sequence found in dataset.")
        print("Try another sentence.")
        return

    # Calculate total frequency
    total = sum(candidates.values())

    # Calculate conditional probabilities
    probabilities = {}

    for word, count in candidates.items():
        probabilities[word] = count / total

    # Sort predictions by probability
    sorted_predictions = sorted(
        probabilities.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # Display results
    print("\n===================================")
    print("NEXT WORD PREDICTION")
    print("===================================")
    print("Input Sentence:", input_sentence)
    print("Selected Model:", n, "-gram")
    print("\nPossible Next Words:")

    for word, probability in sorted_predictions:
        print(word, "->", round(probability * 100, 2), "%")

    # Display final prediction
    predicted_word = sorted_predictions[0][0]

    print("\nPredicted Next Word:", predicted_word)
    print("===================================")

# STEP 7: USER INPUT
while True:
    print("\n===== N-GRAM LANGUAGE MODEL =====")
    print("1. Bigram Model")
    print("2. Trigram Model")
    print("3. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "3":
        print("\nProgram Terminated.")
        break

    elif choice == "1" or choice == "2":
        sentence = input("\nEnter a sentence: ")

        if choice == "1":
            predict_next_word(sentence, 2)
        else:
            predict_next_word(sentence, 3)

    else:
        print("\nInvalid choice! Try again.")
