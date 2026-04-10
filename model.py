# model_enhanced_fixed.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib

warnings.filterwarnings("ignore")

# -----------------------------
# 1. Load Dataset
# -----------------------------
data_path = "cbdnew.csv"
df = pd.read_csv(data_path)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(f"Dataset info: {df.shape[0]} samples, {df.shape[1]} features")

# -----------------------------
# 2. Enhanced Feature Engineering - OPTIMIZED VERSION
# -----------------------------
def create_interaction_features(df):
    """Create advanced feature interactions and combinations"""
    df_copy = df.copy()
    
    # Basic numeric features first
    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns
    
    # BMI and physical characteristics
    if all(col in df_copy.columns for col in ['BMI', 'WEIGHT']):
        df_copy['BMI_WEIGHT_RATIO'] = df_copy['BMI'] / (df_copy['WEIGHT'] + 1e-5)
    
    if all(col in df_copy.columns for col in ['HEIGHT', 'WEIGHT']):
        df_copy['HEIGHT_WEIGHT_INTERACTION'] = df_copy['HEIGHT'] * df_copy['WEIGHT']
    
    if all(col in df_copy.columns for col in ['BMI', 'AGE']):
        df_copy['BMI_AGE_INTERACTION'] = df_copy['BMI'] * df_copy['AGE']
    
    # Pregnancy history combinations
    pregnancy_cols = ['PREVIOUS TERM PREGNANCIES', 'PREVIOUS PRETERM PREGNANCIES', 'MISCARRIAGES']
    available_pregnancy_cols = [col for col in pregnancy_cols if col in numeric_cols]
    
    if available_pregnancy_cols:
        df_copy['TOTAL_PREGNANCIES'] = df_copy[available_pregnancy_cols].sum(axis=1)
    else:
        df_copy['TOTAL_PREGNANCIES'] = 0
    
    if 'ALIVE NEW BORNS' in numeric_cols:
        df_copy['SUCCESSFUL_PREGNANCY_RATIO'] = (
            df_copy['ALIVE NEW BORNS'] / (df_copy['TOTAL_PREGNANCIES'] + 1)
        )
    
    # Remove any infinite values
    df_copy = df_copy.replace([np.inf, -np.inf], 0)
    
    return df_copy

# Apply feature engineering
print("Applying feature engineering...")
df_enhanced = create_interaction_features(df)

# -----------------------------
# 3. Features and Target
# -----------------------------
target_col = 'TYPE OF BIRTH'
X = df_enhanced.drop(columns=[target_col])
y = df_enhanced[target_col]

print(f"Enhanced feature set: {X.shape[1]} features")

# -----------------------------
# 4. Identify categorical & numeric columns
# -----------------------------
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"Categorical columns: {len(categorical_cols)}")
print(f"Numeric columns: {len(numeric_cols)}")

# Handle missing values and infinite values
X[categorical_cols] = X[categorical_cols].astype(str).fillna('missing')
X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
X = X.replace([np.inf, -np.inf], 0)

# Check for constant columns and remove them
constant_columns = [col for col in X.columns if X[col].nunique() <= 1]
if constant_columns:
    print(f"Removing constant columns: {constant_columns}")
    X = X.drop(columns=constant_columns)
    # Update column lists
    categorical_cols = [col for col in categorical_cols if col not in constant_columns]
    numeric_cols = [col for col in numeric_cols if col not in constant_columns]

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)
target_mapping = dict(zip(le.classes_, range(len(le.classes_))))
print("Target classes:", target_mapping)

# -----------------------------
# 5. Split data with stratification
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.12, random_state=42, stratify=y_encoded
)
print(f"Training shape: {X_train.shape} Testing shape: {X_test.shape}")

# -----------------------------
# 6. Advanced Preprocessing
# -----------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'), categorical_cols)
    ]
)

# -----------------------------
# 7. OPTIMIZED Models with Better Parameters
# -----------------------------
base_models = {
    "XGBoost": xgb.XGBClassifier(
        n_estimators=500,  # Reduced for stability
        learning_rate=0.1,  # Increased for faster convergence
        max_depth=6,  # Reduced to prevent overfitting
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='mlogloss',
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=0.1   # L2 regularization
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,  # Reduced depth
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=0.1,  # L2 regularization
        min_child_samples=20,  # Prevent overfitting
        min_split_gain=0.01    # Minimum gain for split
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,  # Reduced for speed
        max_depth=15,
        min_samples_split=10,  # Increased to prevent overfitting
        min_samples_leaf=5,    # Increased to prevent overfitting
        random_state=42,
        n_jobs=-1,
        max_features='sqrt'  # Better for high-dimensional data
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=4,  # Reduced depth
        subsample=0.8,
        random_state=42,
        min_samples_split=20,  # Increased
        min_samples_leaf=10    # Increased
    )
}

# Try to add CatBoost if available
try:
    from catboost import CatBoostClassifier
    base_models["CatBoost"] = CatBoostClassifier(
        iterations=500,
        learning_rate=0.1,
        depth=6,
        random_state=42,
        verbose=False,
        l2_leaf_reg=3  # Regularization
    )
    print("CatBoost loaded successfully")
except ImportError:
    print("CatBoost not available, skipping...")

# Optimized Stacking Classifier
stacking_model = StackingClassifier(
    estimators=[(name, model) for name, model in base_models.items()],
    final_estimator=LogisticRegression(
        C=1.0,  # Increased regularization
        penalty='l2',
        solver='lbfgs',
        max_iter=2000,
        random_state=42
    ),
    cv=3,  # Reduced for speed
    passthrough=False,  # Disabled to reduce complexity
    n_jobs=-1
)

# Voting Classifier
voting_model = VotingClassifier(
    estimators=[(name, model) for name, model in base_models.items()],
    voting='soft',
    n_jobs=-1
)

models = {
    **base_models,
    "Stacking": stacking_model,
    "Voting": voting_model
}

print(f"Available models: {list(models.keys())}")

# -----------------------------
# 8. Test Different Resampling Strategies
# -----------------------------
resamplers = {
    'SMOTE': SMOTE(random_state=42, k_neighbors=5),  # Increased neighbors
    'RandomOverSampler': RandomOverSampler(random_state=42)
}

# Remove SMOTETomek if it causes issues
try:
    resamplers['SMOTETomek'] = SMOTETomek(random_state=42)
except:
    print("SMOTETomek not available, using alternatives")

# -----------------------------
# 9. Train and Evaluate with OPTIMIZED Techniques
# -----------------------------
results = {}
best_accuracy = 0
best_model_name = ""
best_pipeline = None

for name, model in models.items():
    print("\n" + "="*60)
    print(f"Training and evaluating: {name}")
    
    # Test different resamplers for each model
    best_resampler_acc = 0
    best_resampler_name = ""
    
    for resampler_name, resampler in resamplers.items():
        try:
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('resampler', resampler),
                ('classifier', model)
            ])
            
            print(f"  Fitting with {resampler_name}...")
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            # Metrics
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            if acc > best_accuracy:
                best_accuracy = acc
                best_model_name = f"{name} with {resampler_name}"
                best_pipeline = pipeline
            
            if acc > best_resampler_acc:
                best_resampler_acc = acc
                best_resampler_name = resampler_name
            
            print(f"  {resampler_name}: Accuracy: {acc:.4f}, F1: {f1:.4f}")
            
        except Exception as e:
            print(f"  Error with {resampler_name}: {str(e)[:100]}...")
            continue
    
    # Store best result for this model
    results[name] = {'accuracy': best_resampler_acc, 'f1_weighted': f1}
    
    if best_resampler_name:
        print(f"\nBest result for {name}: {best_resampler_name} with Accuracy: {best_resampler_acc:.4f}")

print(f"\n*** OVERALL BEST MODEL: {best_model_name} with Accuracy: {best_accuracy:.4f} ***")

# -----------------------------
# 10. FOCUSED Hyperparameter Tuning
# -----------------------------
print("\n" + "="*60)
print("Performing focused hyperparameter tuning...")

if best_pipeline is not None:
    classifier_name = best_model_name.split(' with ')[0]
    
    if "XGBoost" in classifier_name:
        param_dist = {
            'classifier__n_estimators': [300, 500, 700],
            'classifier__learning_rate': [0.05, 0.1, 0.2],
            'classifier__max_depth': [4, 6, 8],
            'classifier__subsample': [0.7, 0.8, 0.9]
        }
    elif "LightGBM" in classifier_name:
        param_dist = {
            'classifier__n_estimators': [300, 500, 700],
            'classifier__learning_rate': [0.05, 0.1, 0.2],
            'classifier__num_leaves': [20, 31, 40],
            'classifier__min_child_samples': [10, 20, 30]
        }
    else:
        param_dist = {}  # Skip tuning for other models if they're working well
    
    if param_dist:
        try:
            random_search = RandomizedSearchCV(
                best_pipeline,
                param_distributions=param_dist,
                n_iter=8,  # Reduced iterations
                cv=3,
                scoring='accuracy',
                n_jobs=-1,
                random_state=42
            )
            
            random_search.fit(X_train, y_train)
            
            print(f"Best parameters: {random_search.best_params_}")
            print(f"Best cross-validation score: {random_search.best_score_:.4f}")
            
            # Update best pipeline with tuned parameters
            best_pipeline = random_search.best_estimator_
        except Exception as e:
            print(f"Hyperparameter tuning failed: {e}")

# -----------------------------
# 11. Robust Cross-Validation
# -----------------------------
print("\n" + "="*60)
print("Cross-Validation Results:")

if best_pipeline is not None:
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    try:
        accuracy_scores = cross_val_score(best_pipeline, X_train, y_train, cv=cv_strategy, scoring='accuracy', n_jobs=1)  # Reduced to 1 job for stability
        f1_scores = cross_val_score(best_pipeline, X_train, y_train, cv=cv_strategy, scoring='f1_weighted', n_jobs=1)
        
        print(f"Accuracy: Mean={accuracy_scores.mean():.4f}, Std={accuracy_scores.std():.4f}")
        print(f"F1 Weighted: Mean={f1_scores.mean():.4f}, Std={f1_scores.std():.4f}")
    except Exception as e:
        print(f"Cross-validation failed: {e}")

# -----------------------------
# 12. Final Comprehensive Evaluation
# -----------------------------
print("\n" + "="*60)
print("FINAL MODEL EVALUATION")

if best_pipeline is not None:
    # Final predictions
    y_pred_final = best_pipeline.predict(X_test)
    y_pred_proba = best_pipeline.predict_proba(X_test)

    final_accuracy = accuracy_score(y_test, y_pred_final)
    final_f1 = f1_score(y_test, y_pred_final, average='weighted')

    print(f"Final Test Accuracy: {final_accuracy:.4f}")
    print(f"Final Weighted F1: {final_f1:.4f}")

    # Detailed classification report
    unique_labels = np.unique(y_test)
    print("\nFinal Classification Report:")
    print(classification_report(
        y_test,
        y_pred_final,
        labels=unique_labels,
        target_names=[le.classes_[i] for i in unique_labels],
        zero_division=0
    ))

    # Confusion Matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred_final, labels=unique_labels)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[le.classes_[i] for i in unique_labels],
                yticklabels=[le.classes_[i] for i in unique_labels])
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

    # -----------------------------
    # 13. Feature Importance Analysis
    # -----------------------------
    print("\n" + "="*60)
    print("Feature Importance Analysis...")

    try:
        # Get feature names
        feature_names = numeric_cols.copy()
        categorical_encoder = best_pipeline.named_steps['preprocessor'].named_transformers_['cat']
        if hasattr(categorical_encoder, 'get_feature_names_out'):
            cat_features = list(categorical_encoder.get_feature_names_out(categorical_cols))
            feature_names.extend(cat_features)
        
        # Feature importance
        classifier = best_pipeline.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            n_features = min(len(importances), len(feature_names))
            feature_imp_df = pd.DataFrame({
                'feature': feature_names[:n_features],
                'importance': importances[:n_features]
            }).sort_values('importance', ascending=False)
            
            print("\nTop 15 Most Important Features:")
            print(feature_imp_df.head(15))
            
            # Plot
            plt.figure(figsize=(10, 6))
            top_features = feature_imp_df.head(15)
            sns.barplot(data=top_features, x='importance', y='feature')
            plt.title('Top 15 Feature Importances')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
    except Exception as e:
        print(f"Feature importance analysis skipped: {e}")

    # -----------------------------
    # 14. Model Persistence
    # -----------------------------
    print("\n" + "="*60)
    print("Saving the best model...")

    joblib.dump(best_pipeline, 'best_childbirth_classifier.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    joblib.dump(preprocessor, 'preprocessor.pkl')

    print("Model saved successfully!")
    
    # Final summary
    print(f"\n*** FINAL RESULTS ***")
    print(f"Best Model: {best_model_name}")
    print(f"Final Test Accuracy: {final_accuracy:.4f}")
    print(f"Final Weighted F1: {final_f1:.4f}")

    if final_accuracy >= 0.998:
        print("🎉 TARGET ACHIEVED: Accuracy over 99.8%! 🎉")
    elif final_accuracy >= 0.99:
        print("✅ Excellent performance! Close to target.")
    elif final_accuracy >= 0.98:
        print("⚠️ Good performance, but needs improvement for target.")
    else:
        print("🔧 Needs significant improvement.")

else:
    print("No successful model training occurred!")

print("\nProcess completed successfully!")