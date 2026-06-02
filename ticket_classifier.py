import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
df = pd.read_csv(
    "datasets/all_tickets_processed_improved_v3.csv"
)

# Features and labels
X = df["Document"]
y = df["Topic_group"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LogisticRegression(
    max_iter=1000
)

# Train model
model.fit(X_train, y_train)

# Predict categories
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("Classification Accuracy:", round(accuracy * 100, 2), "%")

# Create confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Support Ticket Classification - Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

# Save confusion matrix
plt.savefig("visuals/confusion_matrix.png")

plt.show()

# -----------------------------
# Custom Ticket Prediction
# -----------------------------

sample_ticket = [
    "I cannot login to my account after resetting my password"
]

sample_vector = vectorizer.transform(sample_ticket)

prediction = model.predict(sample_vector)

print("\nSample Ticket:")
print(sample_ticket[0])

print("\nPredicted Category:")
print(prediction[0])
