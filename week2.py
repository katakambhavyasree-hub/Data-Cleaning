import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("car details v4,.csv")

print("FIRST 5 ROWS")
print(df.head())

print("\nDATASET INFO")
print(df.info())

print("\nDATASET SHAPE")
print(df.shape)

print("\nMISSING VALUES")
print(df.isnull().sum())

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

print("\nDuplicates Before:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Duplicates After:", df.duplicated().sum())

df["Engine"] = df["Engine"].str.extract(r'(\d+)')
df["Engine"] = pd.to_numeric(df["Engine"])

df["Max Power"] = df["Max Power"].str.extract(r'([\d.]+)')
df["Max Power"] = pd.to_numeric(df["Max Power"])

df["Max Torque"] = df["Max Torque"].str.extract(r'([\d.]+)')
df["Max Torque"] = pd.to_numeric(df["Max Torque"])

df["Engine"] = df["Engine"].fillna(df["Engine"].median())
df["Max Power"] = df["Max Power"].fillna(df["Max Power"].median())
df["Max Torque"] = df["Max Torque"].fillna(df["Max Torque"].median())

le = LabelEncoder()

categorical_columns = [
    "Make",
    "Model",
    "Fuel Type",
    "Transmission",
    "Location",
    "Color",
    "Owner",
    "Seller Type",
    "Drivetrain"
]

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

X = df.drop("Price", axis=1)
y = df["Price"]

print("\nFeature Shape:", X.shape)
print("Label Shape:", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nMODEL PERFORMANCE")

print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

result = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nPREDICTIONS")
print(result.head(10))