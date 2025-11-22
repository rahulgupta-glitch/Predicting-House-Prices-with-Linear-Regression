import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# --- 1. Data Loading ---
print("--- 1. Loading Data ---")
try:
    # --- THIS LINE HAS BEEN CHANGED ---
    df = pd.read_csv('housing_data.csv') 
except FileNotFoundError:
    # --- THIS ERROR MESSAGE HAS BEEN UPDATED ---
    print("Error: 'housing_data.csv' not found.") 
    print("Please make sure the file is in the same folder as the script.")
    exit()

print("Data loaded successfully.")

# --- 2. Exploratory Data Analysis (EDA) ---
print("\n--- 2. Data Overview ---")
# .info() is critical to see which columns are 'object' (text)
df.info()

# --- 3. Feature Preprocessing (The Most Important Step) ---
print("\n--- 3. Preprocessing Data ---")

# Step 3a: Convert Binary (Yes/No) Columns to 1/0
# List of columns from Housing.csv that have 'yes' or 'no'
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
df[binary_cols] = df[binary_cols].apply(lambda x: x.map({'yes': 1, 'no': 0}))

# Step 3b: Convert Multi-Level Categorical Column (One-Hot Encoding)
# 'furnishingstatus' has 3 values. We use get_dummies to create new columns.
status_dummies = pd.get_dummies(df['furnishingstatus'], drop_first=True, dtype=int)
# drop_first=True avoids the "dummy variable trap"

# Add new dummy columns to the dataframe and drop the original
df = pd.concat([df, status_dummies], axis=1)
df.drop('furnishingstatus', axis=1, inplace=True)

print("Preprocessing complete. 'yes/no' and 'furnishingstatus' converted to numbers.")

# --- 4. Define Features (X) and Target (y) ---
print("\n--- 4. Defining Features and Target ---")
# 'y' is the 'price' we want to predict
y = df['price']
# 'X' is all other columns that we use to make the prediction
X = df.drop('price', axis=1)

# --- 5. Split the Data ---
print("--- 5. Splitting Data into Train and Test Sets ---")
# We split 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 6. Feature Scaling ---
print("--- 6. Scaling Features ---")
# We scale only the numeric columns.
# The 1/0 columns we created are already on a good scale.
numeric_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']

scaler = StandardScaler()

# IMPORTANT: We .fit_transform() on the training data
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])

# ...and ONLY .transform() on the test data to prevent data leakage
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

print("Numeric features (area, bedrooms, etc.) have been scaled.")

# --- 7. Build and Train the Linear Regression Model ---
print("\n--- 7. Training the Model ---")
model = LinearRegression()
model.fit(X_train, y_train)
print("Model training complete.")

# --- 8. Evaluate the Model ---
print("\n--- 8. Evaluating Model Performance ---")
y_pred = model.predict(X_test)

# Calculate R-squared: How much of the price variation our model can explain
r2 = r2_score(y_test, y_pred)
# Calculate Mean Absolute Error: The average $ amount our prediction is off by
mae = mean_absolute_error(y_test, y_pred)
# Calculate Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

print(f"R-squared (R²): {r2:.4f}")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Mean Squared Error (MSE): {mse:,.2f}")

# --- 9. Visualize Results ---
print("\n--- 9. Visualizing Results ---")
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
# Add a 45-degree line representing perfect predictions
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--', color='red', lw=2)
plt.title('Actual vs. Predicted House Prices')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.grid(True)
plt.show()

print("Project complete.")