import pandas as pd
import matplotlib.pyplot as plt

# load data
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Data Understanding

# first 5 rows
print(df.head())

# number of rows and columns
print("Shape:", df.shape)

# data types and nulls
df.info()

# convert TotalCharges from text to numeric (blank values become NaN)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# statistical summary
print(df.describe())

# number of unique values per column
print(df.nunique())

# distribution of values (target column)
print(df["Churn"].value_counts())

# Data Quality Checking

# check nulls in every column
print("Nulls per column:")
print(df.isnull().sum())

# show the rows with null TotalCharges (tenure = 0, so they are new customers)
print(df[df["TotalCharges"].isnull()][["tenure", "MonthlyCharges", "TotalCharges"]])

# fill nulls: new customers have paid nothing yet, so TotalCharges = 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# drop id column
df = df.drop(columns=["customerID"])

# check duplicates
print("Duplicate rows:", df.duplicated().sum())

# drop duplicates
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after dropping duplicates:", df.shape)

# check outliers with a boxplot
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
df[num_cols].plot(kind="box", subplots=True, layout=(1, 3), figsize=(10, 4))
plt.tight_layout()
plt.show()

# Encoding

# target: Yes/No to 1/0
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# binary columns: label encoding
binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_cols:
    df[col] = df[col].map({"Yes": 1, "No": 0})
df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

# Contract: ordinal encoding (it has a natural order)
df["Contract"] = df["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})

# other categorical columns: one-hot encoding
onehot_cols = ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
               "PaymentMethod"]
df = pd.get_dummies(df, columns=onehot_cols, drop_first=True, dtype=int)

print(df.shape)
print(df.dtypes)

# Split
from sklearn.model_selection import train_test_split

# features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# train / test split (80% / 20%), keeping the churn ratio the same in both
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Train:", X_train.shape, "Test:", X_test.shape)

# Scaling (after the split)
from sklearn.preprocessing import StandardScaler

scale_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
scaler = StandardScaler()

# fit on train only, then apply the same scaling to test
X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test[scale_cols] = scaler.transform(X_test[scale_cols])

print(X_train[scale_cols].describe().loc[["mean", "std"]])

