# Support Ticket Classification & Prioritization

## Project Overview

This project uses Machine Learning and Natural Language Processing (NLP) to automatically classify IT support tickets into different categories.

The system analyzes ticket text and predicts the most appropriate category, helping support teams reduce manual effort and improve response times.



## Objective

To build a machine learning model that can:

* Read support ticket descriptions
* Classify tickets into categories
* Improve ticket routing efficiency
* Support faster issue resolution



## Dataset

Dataset Used:

IT Service Ticket Classification Dataset

File:

all_tickets_processed_improved_v3.csv



## Technologies Used

* Python
* Pandas
* Scikit-learn
* Matplotlib
* Seaborn



## Machine Learning Workflow

### 1. Data Collection

Loaded support ticket data from the dataset.

### 2. Text Processing

Converted ticket text into numerical features using TF-IDF Vectorization.

### 3. Model Training

Used Logistic Regression for multi-class classification.

### 4. Evaluation

Evaluated model performance using:

* Accuracy Score
* Confusion Matrix

### 5. Prediction

The model predicts the category of new support tickets.



## Results

Classification Accuracy:

84.58%

Example Prediction:

Ticket:

"I cannot login to my account after resetting my password"

Predicted Category:

Access



## Visualizations

Confusion Matrix:

visuals/confusion_matrix.png


## Project Structure

support-ticket-classification/

├── datasets/

│ └── all_tickets_processed_improved_v3.csv

├── visuals/

│ └── confusion_matrix.png

├── ticket_classifier.py

├── requirements.txt

└── README.md



## Business Impact

This solution can help organizations:

* Automatically categorize support tickets
* Reduce manual ticket sorting
* Improve operational efficiency
* Speed up customer support response times
* Enhance customer satisfaction



## Author

Created as part of the Future Interns Machine Learning Internship Program.
