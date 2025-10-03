from sklearn.datasets import load_iris
import pandas as pd

# Load the dataset
iris = load_iris()

# Put it into a DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add species column
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Preview first rows
print(df.head())
# Structure and data types
print(df.info())

# Basic statistics
print(df.describe())

# Count of each species
print(df["species"].value_counts())

# Check missing values
print(df.isnull().sum())


# Mean petal length per species
print(df.groupby("species")["petal length (cm)"].mean())

# Max sepal width per species
print(df.groupby("species")["sepal width (cm)"].max())


import matplotlib.pyplot as plt
import seaborn as sns

# 1. Histogram of sepal length
df["sepal length (cm)"].plot(kind="hist", bins=20, title="Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.show()

# 2. Bar chart: average petal length per species
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", title="Avg Petal Length per Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Scatter plot: Sepal length vs Petal length
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.show()

# 4. Line chart: Sepal length (first 30 samples)
plt.plot(df["sepal length (cm)"][:30])
plt.title("Sepal Length for First 30 Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.show()
