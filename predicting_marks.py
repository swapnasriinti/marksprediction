
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("student_data.csv")

# Features (inputs)
X = data[['ConceptUnderstanding', 'Attendance', 'Assignments', 'PreviousScore']]

# Target (output)
y = data['Marks']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Take user input
concept = float(input("Enter Concept Understanding (0-10): "))
attendance = float(input("Enter Attendance (%): "))
assignments = float(input("Enter Assignment Score (0-10): "))
previous = float(input("Enter Previous Score: "))

# Predict
prediction = model.predict([[concept, attendance, assignments, previous]])
predicted_marks = prediction[0]

print(f"Predicted Marks: {prediction[0]:.2f}")

labels = ['Predicted Marks', 'Average Marks']
values = [predicted_marks, data['Marks'].mean()]

plt.bar(labels, values)
plt.title("Predicted vs Average Marks")
plt.ylabel("Marks")
plt.show()

