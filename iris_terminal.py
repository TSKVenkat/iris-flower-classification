import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚀 Iris Species Classification with Logistic Regression")
    print("=" * 60)
    
    # Load data
    print("🌸 Loading Iris Dataset...")
    df = pd.read_csv('Iris.csv')
    print(f"Dataset Shape: {df.shape}")
    print(f"Classes: {df['Species'].value_counts().to_dict()}")
    
    # Prepare data
    print("\n🔧 Preprocessing Data...")
    feature_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    X = df[feature_cols].values
    
    # Encode species
    species_mapping = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
    y = df['Species'].map(species_mapping).values
    target_names = ['Setosa', 'Versicolor', 'Virginica']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training samples: {len(X_train_scaled)}, Test samples: {len(X_test_scaled)}")
    
    # Train model
    print("\n🤖 Training Logistic Regression Model...")
    model = LogisticRegression(max_iter=1000, random_state=42, multi_class='ovr')
    model.fit(X_train_scaled, y_train)
    print("✅ Training completed!")
    
    # Evaluate
    print("\n📊 Model Evaluation...")
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"Training Accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
    print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=target_names))
    
    print(f"Confusion Matrix:")
    cm = confusion_matrix(y_test, y_test_pred)
    print("     Predicted")
    print("   ", "  ".join([f"{name:>8}" for name in target_names]))
    for i, name in enumerate(target_names):
        print(f"{name:>8}", "  ".join([f"{cm[i,j]:>8}" for j in range(len(target_names))]))
    
    # Feature importance
    print(f"\n🔍 Feature Coefficients (One-vs-Rest):")
    for i, class_name in enumerate(target_names):
        print(f"\n{class_name} vs Others:")
        for j, feature in enumerate(feature_cols):
            coef = model.coef_[i, j]
            direction = "↑" if coef > 0 else "↓"
            print(f"  {feature:>15}: {coef:>8.4f} {direction}")
    
    # Mathematical demonstration
    print(f"\n🧮 Mathematical Insights:")
    print(f"Intercepts (bias terms): {model.intercept_}")
    print(f"Decision boundaries: wᵀx + b = 0 for each class vs others")
    
    # Test predictions
    print(f"\n🎯 Test Predictions on Known Samples:")
    test_samples = [
        ([5.1, 3.5, 1.4, 0.2], "Expected: Setosa"),
        ([6.0, 3.0, 4.5, 1.5], "Expected: Versicolor"),
        ([6.5, 3.0, 5.8, 2.2], "Expected: Virginica"),
    ]
    
    for sample, expected in test_samples:
        sample_scaled = scaler.transform([sample])
        pred = model.predict(sample_scaled)[0]
        proba = model.predict_proba(sample_scaled)[0]
        
        print(f"\nInput: {sample}")
        print(f"{expected}")
        print(f"Predicted: {target_names[pred]}")
        print(f"Probabilities: " + " | ".join([f"{target_names[i]}: {p:.3f}" for i, p in enumerate(proba)]))
    
    print(f"\n✅ Logistic Regression Analysis Complete!")
    print(f"Model successfully uses sigmoid function with One-vs-Rest strategy")

if __name__ == "__main__":
    main()