import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Suppress warnings
warnings.filterwarnings('ignore')


def perform_eda(df, data_path):
    """
    Performs Exploratory Data Analysis, prints findings,
    and saves "before" plots.
    """
    print("--- Starting Exploratory Data Analysis (EDA) ---")

    output_dir = os.path.dirname(data_path)
    if not output_dir:
        output_dir = '.'  # Default to current directory if path is just a filename

    print(f"\n[EDA] Saving plots to: {os.path.abspath(output_dir)}")

    print("\n[EDA] Dataset Info:")
    df.info()

    print("\n[EDA] Descriptive Statistics (Raw Data):")
    print(df.describe())

    print("\n[EDA] Checking for 'impossible' zero values (Missing Data):")
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in zero_cols:
        zero_count = (df[col] == 0).sum()
        print(f"- {col}: {zero_count} zero values ({(zero_count / len(df) * 100):.2f}%)")

    print("\n[EDA] Visualizing data distributions (saving 'before' plots)...")
    # Set style
    sns.set_style("whitegrid")

    # Plot histograms for key features with '0' values
    for col in zero_cols:
        plt.figure(figsize=(10, 5))
        sns.histplot(df[col], kde=True, bins=50)
        plt.title(f'Histogram of {col} (Before Imputation)')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plot_filename = os.path.join(output_dir, f'{col.lower()}_histogram_before.png')
        plt.savefig(plot_filename)
        plt.close()  # Close plot to save memory
        print(f"- Saved: {plot_filename}")

    # Plot outcome distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Outcome', data=df)
    plt.title('Distribution of Outcome (0=No Diabetes, 1=Diabetes)')
    plot_filename = os.path.join(output_dir, 'outcome_distribution.png')
    plt.savefig(plot_filename)
    plt.close()
    print(f"- Saved: {plot_filename}")

    print("\n--- EDA Complete ---")


def train_and_save_model(data_path='diabetes.csv'):
    """
    Loads data, performs imputation, scaling, trains a
    Random Forest model, and saves the model, scaler, plots, and accuracy.
    """
    print("--- Starting Model Training ---")

    # --- 1. Load Data ---
    try:
        df = pd.read_csv(data_path)
        print(f"Successfully loaded '{data_path}'.")
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found.")
        print("Please make sure 'diabetes.csv' is in the same directory.")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Get output directory from data_path
    output_dir = os.path.dirname(data_path)
    if not output_dir:
        output_dir = '.'  # Default to current directory

    # --- 2. Perform EDA ---
    # This will print stats and save "before" plots
    perform_eda(df, data_path)

    # --- 3. Data Preprocessing (as planned in Roadmap) ---

    # Step 1: Handle '0' values (Imputation)
    # Replace impossible '0's with NaN
    impute_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[impute_cols] = df[impute_cols].replace(0, np.nan)
    print("\n[Train] Replaced '0' values with NaN for imputation.")

    # Define features (X) and target (y)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Step 3: Split data (stratified)
    # Splitting *before* imputation/scaling to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[Train] Split data: {len(X_train)} train samples, {len(X_test)} test samples.")

    # Step 1 (cont.): Apply Imputation
    imputer = SimpleImputer(strategy='mean')
    X_train_imputed = imputer.fit_transform(X_train[impute_cols])
    X_test_imputed = imputer.transform(X_test[impute_cols])

    # Put imputed data back into DataFrame
    X_train[impute_cols] = X_train_imputed
    X_test[impute_cols] = X_test_imputed
    print("[Train] Mean imputation applied.")

    # Step 2: Apply Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("[Train] StandardScaler applied.")

    # --- NEW: Save "After" Plots (as requested) ---
    print("\n[Train] Saving 'after' data distributions (post-imputation & scaling)...")

    # Create a DataFrame for the scaled training data to easily plot
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)

    # Plot histograms for the same key features
    for col in impute_cols:  # Use impute_cols list
        plt.figure(figsize=(10, 5))
        sns.histplot(X_train_scaled_df[col], kde=True, bins=30)
        plt.title(f'Histogram of {col} (After Imputation & Scaling)')
        plt.xlabel(f'Scaled {col}')
        plt.ylabel('Frequency')
        plot_filename = os.path.join(output_dir, f'{col.lower()}_histogram_after.png')
        plt.savefig(plot_filename)
        plt.close()  # Close plot to save memory
        print(f"- Saved: {plot_filename}")
    # --- End of New Plotting Code ---

    # --- 4. Model Training & Evaluation (Step 3) ---
    # Model changed from LogisticRegression to RandomForestClassifier
    print("[Train] Training RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    print("[Train] Random Forest model trained.")

    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n--- Model Evaluation (Test Set) ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # --- 5. Model Persistence (Step 4) ---
    try:
        joblib.dump(model, 'diabetes_model.joblib')
        joblib.dump(scaler, 'scaler.joblib')  # Save the scaler
        joblib.dump(accuracy, 'model_accuracy.joblib')
        print("\n[Train] Successfully saved model, scaler, and accuracy to disk.")
    except Exception as e:
        print(f"\nError saving model files: {e}")

    print("\n--- Training Script Finished ---")


if __name__ == '__main__':
    train_and_save_model()

