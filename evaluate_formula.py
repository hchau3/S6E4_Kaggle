# Based on findings of https://www.kaggle.com/code/cdeotte/original-data-exact-formula

import pandas as pd
import numpy as np
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
import json

# Load train data
train_df = pd.read_csv('data/train.csv')

# Define the classification function based on the formula
def classify_irrigation_need(row):
    Soil_Moisture = row['Soil_Moisture']
    Rainfall_mm = row['Rainfall_mm']
    Temperature_C = row['Temperature_C']
    Wind_Speed_kmh = row['Wind_Speed_kmh']
    Crop_Growth_Stage = row['Crop_Growth_Stage']
    Mulching_Used = row['Mulching_Used']
    
    # Calculate high_score
    high_score = (2 * (Soil_Moisture < 25) + 
                  2 * (Rainfall_mm < 300) + 
                  (Temperature_C > 30) + 
                  (Wind_Speed_kmh > 10))
    
    # Calculate low_score
    low_score = (2 * (Crop_Growth_Stage == 'Harvest') + 
                 2 * (Crop_Growth_Stage == 'Sowing') + 
                 (Mulching_Used == 'Yes'))
    
    # Calculate final score
    score = high_score - low_score
    
    # Return classification
    if score <= 0:
        return 'Low'
    elif score <= 3:
        return 'Medium'
    else:
        return 'High'

# Apply the formula to all rows
print("Classifying rows based on formula...")
train_df['Prediction'] = train_df.apply(classify_irrigation_need, axis=1)

# Get actual labels
y_true = train_df['Irrigation_Need'].values
y_pred = train_df['Prediction'].values

# Calculate balanced accuracy
balanced_acc = balanced_accuracy_score(y_true, y_pred)

print("\n" + "="*60)
print("FORMULA CLASSIFICATION RESULTS")
print("="*60)
print(f"\nBalanced Accuracy: {balanced_acc:.4f}")
print(f"\nTotal rows classified: {len(train_df)}")

# Classification report
print("\n" + "-"*60)
print("CLASSIFICATION REPORT:")
print("-"*60)
print(classification_report(y_true, y_pred))

# Confusion matrix
print("\n" + "-"*60)
print("CONFUSION MATRIX:")
print("-"*60)
cm = confusion_matrix(y_true, y_pred)
print(cm)

# Show distribution
print("\n" + "-"*60)
print("CLASS DISTRIBUTION:")
print("-"*60)
print("Actual:")
print(train_df['Irrigation_Need'].value_counts())
print("\nPredicted:")
print(train_df['Prediction'].value_counts())

# Save results
results = {
    'balanced_accuracy': float(balanced_acc),
    'total_samples': len(train_df),
    'confusion_matrix': cm.tolist(),
    'class_distribution_actual': train_df['Irrigation_Need'].value_counts().to_dict(),
    'class_distribution_predicted': train_df['Prediction'].value_counts().to_dict()
}

with open('results/formula_evaluation.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\nResults saved to results/formula_evaluation.json")
