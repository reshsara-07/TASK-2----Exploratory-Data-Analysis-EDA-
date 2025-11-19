import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("iris.csv")

print("\n==== First 5 Rows ====")
print(df.head())

print("\n==== Summary Statistics ====")
print(df.describe())

print("\n==== Missing Values ====")
print(df.isnull().sum())

plt.figure(figsize=(10, 6))
df.hist()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(data=df)
plt.show()

plt.figure(figsize=(8, 5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.show()

sns.pairplot(df)
plt.show()
