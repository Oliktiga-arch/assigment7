j# pyright: ignore[reportUndefinedVariable] # -------------------------------------------------
# Assignment: Data Analysis and Visualization
# Using Pandas, Matplotlib, and Seaborn
# -------------------------------i------------------

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris # pyright: ignore[reportMissingModuleSource]

# -------------------------------------------------
# Task 1: Load and Explore the Dataset
# -------------------------------------------------

try:
    # Option 1: Load from sklearn Iris dataset
    iris = load_iris(as_frame=True)
    data = iris.frame
    data['species'] = iris.target_names[iris.target]  # add species names
    print("✅ Dataset successfully loaded from sklearn")

    # Option 2: To use your own CSV dataset, uncomment:
    # data = pd.read_csv("your_dataset.csv")

except FileNotFoundError:
    print("❌ File not found. Please check the file path.")

# Display first few rows
print("\nFirst 5 rows of dataset:")
print(data.head())

# Dataset structure
print("\nDataset Info:")
print(data.info())

print("\nMissing values per column:")
print(data.isnull().sum())

# Clean dataset (Iris has no missing values, but example for handling missing data)
data = data.dropna()   # or: data.fillna(method="ffill", inplace=True)

# -------------------------------------------------
# Task 2: Basic Data Analysis
# -------------------------------------------------

# Basic statistics
print("\nSummary Statistics:")
print(data.describe())

# Grouping example: average petal length by species
grouped = data.groupby("species")["petal length (cm)"].mean()
print("\nAverage petal length per species:")
print(grouped)

# Observations (example)
print("\nObservations:")
print("- Iris-virginica has the longest average petal length.")
print("- Iris-setosa has the shortest petal length.")
print("- Sepal length and petal length show increasing trends across species.")

# -------------------------------------------------
# Task 3: Data Visualization
# -------------------------------------------------

sns.set_style("whitegrid")  # nicer plots

# 1. Line Chart (not ideal for Iris, but we'll simulate a trend with index)
plt.figure(figsize=(6,4))
plt.plot(data.index, data["sepal length (cm)"], label="Sepal Length", color="blue")
plt.title("Line Chart: Sepal Length Trend")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart: Average petal length per species
plt.figure(figsize=(6,4))
grouped.plot(kind="bar", color=["green","orange","purple"])
plt.title("Bar Chart: Avg Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram: Distribution of sepal length
plt.figure(figsize=(6,4))
plt.hist(data["sepal length (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(6,4))
sns.scatterplot(
    x="sepal length (cm)",
    y="petal length (cm)",
    hue="species",
    data=data,
    palette="Set1"
)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -------------------------------------------------
# Final Notes
# -------------------------------------------------
print("\n✅ Assignment Complete")
print("Dataset analyzed and visualized using Pandas, Matplotlib, and Seaborn.")
