import pandas as pd


df = pd.read_excel("clg power bi.xlsx")

print("First 5 Rows:")
print(df.head())


print("\nLast 5 Rows:")
print(df.tail())


print("\nDataset Information:")
print(df.info())


print("\nNumber of Rows and Columns:")
print(df.shape)


print("\nMissing Values:")
print(df.isnull().sum())


print("\nDuplicate Rows:")
print(df.duplicated().sum())


df = df.drop_duplicates()

df["Amount"] = df["Amount"].fillna(df["Amount"].mean())
df["Boxes Shipped"] = df["Boxes Shipped"].fillna(df["Boxes Shipped"].mean())

df["Sales Person"] = df["Sales Person"].fillna("Unknown")
df["Country"] = df["Country"].fillna("Unknown")
df["Product"] = df["Product"].fillna("Unknown")


df["Date"] = pd.to_datetime(df["Date"])


df.rename(columns={
    "Sales Person": "Sales_Person",
    "Boxes Shipped": "Boxes_Shipped"
}, inplace=True)


print("\nData Types:")
print(df.dtypes)


print("\nSummary Statistics:")
print(df.describe())

df.to_excel("cleaned_clg_power_bi.xlsx", index=False)

print("\nDataset cleaned successfully!")
print("Cleaned file saved as: cleaned_clg_power_bi.xlsx")