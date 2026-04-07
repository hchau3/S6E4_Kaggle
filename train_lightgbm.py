# %%
"""
LightGBM Model Training with Hyperparameter Tuning for Irrigation Prediction
- Handles class imbalance with class weights
- Tunes hyperparameters using Optuna
- Saves metrics periodically
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from optuna.pruners import MedianPruner
from optuna.integration import LightGBMPruningCallback
import sklearn.preprocessing as preprocessing
import sklearn.compose as compose
import sklearn.pipeline as pipeline
import sklearn.model_selection as model_selection
import sklearn.metrics as metrics
from sklearn import set_config
import joblib
import json
import os
from datetime import datetime

set_config(transform_output="pandas")

# Ensure output directories exist
os.makedirs('results', exist_ok=True)
os.makedirs('submissions', exist_ok=True)

# %%
# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("Loading data...")
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

print(f"Original training set size: {len(train)}")
print(f"Target variable distribution:\n{train['Irrigation_Need'].value_counts()}\n")

# Separate features and target
X = train.drop(columns='Irrigation_Need')
y = train['Irrigation_Need']

# Identify feature types
numeric_features = ['Soil_Moisture', 'Rainfall_mm', 'Temperature_C', 'Wind_Speed_kmh']
categorical_features = ['Crop_Growth_Stage', 'Mulching_Used']

print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}\n")

# %%
# ============================================================================
# 2. SPLIT INTO TRAIN/VALIDATION BEFORE PREPROCESSING
# ============================================================================
print("Creating train/validation split (80/20)...")

# Split data FIRST to prevent data leakage: 80% train, 20% validation
X_train, X_val, y_train, y_val = model_selection.train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Train samples: {len(X_train)}, Validation samples: {len(X_val)}")
print(f"Train target distribution:\n{y_train.value_counts()}\n")

# %%
# ============================================================================
# 3. CREATE PREPROCESSING PIPELINE
# ============================================================================
print("Creating preprocessing pipeline...")

# For categorical features: OneHotEncoder
categorical_transformer = pipeline.Pipeline([
    ('onehot', preprocessing.OneHotEncoder(
        sparse_output=False,
        handle_unknown='ignore',
        drop='first'
    ))
])

# Combine preprocessing steps
preprocessor = compose.ColumnTransformer([
    ('var1_bin', preprocessing.Binarizer(threshold=25), ['Soil_Moisture']), 
    ('var2_bin', preprocessing.Binarizer(threshold=30), ['Temperature_C']), 
    ('var3_bin', preprocessing.Binarizer(threshold=300), ['Rainfall_mm']), 
    ('var4_bin', preprocessing.Binarizer(threshold=10), ['Wind_Speed_kmh']), 
    ('categorical', categorical_transformer, categorical_features)
], remainder='drop')

# Fit preprocessor ONLY on training set to prevent data leakage
preprocessor.fit(X_train)
print("✓ Preprocessor fitted on training set only\n")

# %%
# ============================================================================
# 4. HANDLE CLASS IMBALANCE
# ============================================================================
# LightGBM handles this natively via class_weight='balanced', 
# but calculating for informational purposes.
print("Computing class weights for imbalanced classes...")
class_counts = y_train.value_counts().sort_index()
total_samples = len(y_train)
unique_classes = len(class_counts)

class_weights = {
    cls: total_samples / (unique_classes * count) 
    for cls, count in class_counts.items()
}

print(f"Informational Class weights: {class_weights}\n")

# %%
# ============================================================================
# 5. HYPERPARAMETER TUNING WITH OPTUNA
# ============================================================================
print("Starting hyperparameter tuning with Optuna...\n")

# Transform training and validation sets using the fitted preprocessor
X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)

# Storage for trial results
trial_results = []
best_score = -np.inf
best_params = None
best_trial_num = 0

# Custom metric for Optuna
def balanced_accuracy_metric(y_true, y_pred):
    y_pred_labels = np.argmax(y_pred, axis=1)
    score = metrics.balanced_accuracy_score(y_true, y_pred_labels)
    return 'balanced_accuracy', score, True

def objective(trial):
    """Objective function for Optuna optimization."""
    global best_score, best_params, best_trial_num
    
    # Define hyperparameter search space for LightGBM
    params = {
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 30),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.0, 1.0),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.0, 1.0),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
        'max_depth': trial.suggest_int('max_depth', 3, 20)
    }
    
    # Create classifier with suggested hyperparameters
    try:
        classifier = lgb.LGBMClassifier(
            **params,
            class_weight='balanced',
            random_state=42,
            num_threads=1,
            verbosity=-1
        )
        
        # Train ONLY on training set
        classifier.fit(
            X_train_transformed, 
            y_train,
            eval_set=[(X_val_transformed, y_val)],
            eval_metric=balanced_accuracy_metric, 
            callbacks=[LightGBMPruningCallback(trial, "balanced_accuracy")]
        )
        
        # Evaluate on validation set
        y_pred = classifier.predict(X_val_transformed)
        
        # Calculate balanced accuracy score
        score = metrics.balanced_accuracy_score(y_val, y_pred)
        
        # Store trial results
        trial_result = {
            'trial_num': trial.number,
            'timestamp': datetime.now().isoformat(),
            'params': params,
            'balanced_accuracy': float(score),
            'status': 'completed'
        }
        trial_results.append(trial_result)
        
        # Update best score
        if score > best_score:
            best_score = score
            best_params = params.copy()
            best_trial_num = trial.number
        
        if (trial.number + 1) % 5 == 0:
            save_trial_metrics(trial_results)
            print(f"Trial {trial.number + 1}: BA={score:.4f} (Best: {best_score:.4f})")
        
        return score
    
    except Exception as e:
        print(f"Trial {trial.number} failed: {str(e)}")
        trial_results.append({
            'trial_num': trial.number,
            'timestamp': datetime.now().isoformat(),
            'params': params,
            'status': 'failed',
            'error': str(e)
        })
        return -np.inf

def save_trial_metrics(results):
    with open('results/trial_metrics.json', 'w') as f:
        json.dump(results, f, indent=2)

# Create Optuna study and optimize
study = optuna.create_study(
    study_name='sample_tuning',
    direction='maximize',
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    sampler=optuna.samplers.TPESampler(seed=42)
)

study.optimize(objective, n_trials=64, show_progress_bar=True)

# Save final metrics
save_trial_metrics(trial_results)

# Print optimization summary
print("\n" + "="*70)
print("OPTIMIZATION SUMMARY")
print("="*70)
print(f"Best Trial: {best_trial_num}")
print(f"Best Balanced Accuracy: {best_score:.4f}")
print(f"\nBest Hyperparameters:")
for param, value in sorted(best_params.items()):
    print(f"  {param}: {value}")



# %%
# ============================================================================
# 6. TRAIN FINAL MODEL WITH BEST HYPERPARAMETERS
# ============================================================================
print("\n" + "="*70)
print("TRAINING FINAL MODEL")
print("="*70)

# Re-fit the preprocessor on the training data
preprocessor.fit(X_train)
X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)

# Create final classifier with best hyperparameters
final_classifier = lgb.LGBMClassifier(
    **best_params,
    class_weight='balanced',
    random_state=42,
    num_threads=1,
    verbosity=-1
)

# Train on training set
final_classifier.fit(X_train_transformed, y_train)

# Evaluate on validation sets
y_pred_val = final_classifier.predict(X_val_transformed)
y_prob_val = final_classifier.predict_proba(X_val_transformed).round(3)

val_ba = metrics.balanced_accuracy_score(y_val, y_pred_val)
val_acc = metrics.accuracy_score(y_val, y_pred_val)

print(f"\nFinal Model - Validation Set:")
print(f"  Balanced Accuracy: {val_ba:.4f}")
print(f"  Accuracy: {val_acc:.4f}")
print(f"\nClassification Report (Validation Set):\n{metrics.classification_report(y_val, y_pred_val)}")

# Cleaner probability extraction
classes = list(final_classifier.classes_)

preds = pd.DataFrame({
    'id': X_val['id'],
    'Truth': y_val,
    'Prediction': y_pred_val,
    'Correct': y_val == y_pred_val,
    'Prob_High': y_prob_val[:, classes.index('High')] if 'High' in classes else 0,
    'Prob_Medium': y_prob_val[:, classes.index('Medium')] if 'Medium' in classes else 0,
    'Prob_Low': y_prob_val[:, classes.index('Low')] if 'Low' in classes else 0
})

# Save results
preds.to_csv('results/lightgbm_tuned_v2.csv', index=False)
print(f"✓ Predictions saved to: results/lightgbm_tuned_v2.csv")

# %%
# ============================================================================
# 7. SAVE MODEL AND RESULTS
# ============================================================================
print("\nSaving model and results...")

# Create a full pipeline for final model (preprocessor + classifier)
final_model = pipeline.Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', final_classifier)
])

# Save model
joblib.dump(final_model, 'results/lightgbm_tuned_v2.xz')

# Save best parameters
with open('results/best_hyperparameters_v2.json', 'w') as f:
    json.dump(best_params, f, indent=2)

# Save comprehensive results
results_summary = {
    'optimization_complete': True,
    'best_trial': best_trial_num,
    'best_validation_balanced_accuracy': float(best_score),
    'best_hyperparameters': best_params,
    'training_set_size': len(X_train),
    'validation_set_size': len(X_val),
    'class_weights': class_weights,
    'final_model_val_balanced_accuracy': float(val_ba),
    'final_model_val_accuracy': float(val_acc),
    'total_trials': len(trial_results),
    'timestamp': datetime.now().isoformat()
}

with open('results/optimization_results_v2.json', 'w') as f:
    json.dump(results_summary, f, indent=2)

print("✓ Model saved to: results/lightgbm_tuned_v2.xz")
print("✓ Trial metrics saved to: results/trial_metrics_v2.json")
print("✓ Best hyperparameters saved to: results/best_hyperparameters_v2.json")
print("✓ Results summary saved to: results/optimization_results_v2.json")

# %%
# ============================================================================
# 8. MAKE PREDICTIONS ON TEST SET
# ============================================================================
print("\n" + "="*70)
print("GENERATING TEST PREDICTIONS")
print("="*70)

# Make predictions
test_preds = final_model.predict(test)

# Create submission dataframe
submission = pd.DataFrame({
    'id': test['id'],
    'Irrigation_Need': test_preds
})

# Save submission
submission.to_csv('submissions/lightgbm_tuned_v2.csv', index=False)
print(f"✓ Submission saved to: submissions/lightgbm_tuned_v2.csv")
print(f"Submission shape: {submission.shape}")
print(f"Prediction distribution:\n{pd.Series(test_preds).value_counts()}\n")

print("="*70)
print("TRAINING COMPLETE!")
print("="*70)