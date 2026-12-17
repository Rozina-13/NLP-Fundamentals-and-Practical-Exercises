import math

# STEP 1: Documents and Preprocessing
documents = [
    "the cat sat on the mat",
    "the dog sat on the log",
    "cats and dogs are great pets",
]

tokenized = [doc.lower().split() for doc in documents]

# STEP 2: Vocabulary
vocab = sorted(set(word for doc in tokenized for word in doc))

print("Vocabulary:", vocab)

# STEP 3: Bag of Words
def bag_of_words(tokens, vocab):
    return [tokens.count(word) for word in vocab]


bow = [bag_of_words(doc, vocab) for doc in tokenized]

print("\nBag of Words:")

for i, vec in enumerate(bow):
    print(f"Doc {i + 1}:", vec)

# STEP 4: TF-IDF
N = len(documents)


def tf(tokens, word):
    return tokens.count(word) / len(tokens)


def idf(word):
    docs_with_word = sum(1 for doc in tokenized if word in doc)
    return math.log(N / docs_with_word)


tfidf = [
    [tf(doc, word) * idf(word) for word in vocab]
    for doc in tokenized
]

print("\nTF-IDF:")

for i, vec in enumerate(tfidf):
    print(f"Doc {i + 1}:", [round(v, 3) for v in vec])

# STEP 5: Cosine Similarity
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


print("\nCosine Similarity:")

for i in range(N):
    for j in range(i + 1, N):
        print(
            f"Doc {i + 1} vs Doc {j + 1}: "
            f"BoW = {cosine_similarity(bow[i], bow[j]):.3f} "
            f"TF-IDF = {cosine_similarity(tfidf[i], tfidf[j]):.3f}"
        )
