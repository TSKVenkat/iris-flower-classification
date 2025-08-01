import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class IrisClassifier:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_names = None
        
    def load_and_explore_data(self, csv_path='Iris.csv'):
        """Load the iris dataset and perform initial exploration"""
        print("🌸 Loading Iris Dataset...")
        
        # Load data
        self.df = pd.read_csv(csv_path)
        
        # Basic info
        print(f"\nDataset Shape: {self.df.shape}")
        print(f"Features: {self.df.columns.tolist()}")
        
        # Display first few rows
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        # Check for missing values
        print(f"\nMissing values: {self.df.isnull().sum().sum()}")
        
        # Class distribution
        print("\nClass Distribution:")
        print(self.df['Species'].value_counts())
        
        # Statistical summary
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        return self.df
    
    def visualize_data(self):
        """Create visualizations to understand the data"""
        # Set up the plotting style
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Species distribution
        axes[0, 0].pie(self.df['Species'].value_counts().values, 
                       labels=self.df['Species'].value_counts().index,
                       autopct='%1.1f%%', startangle=90)
        axes[0, 0].set_title('Species Distribution')
        
        # Correlation heatmap
        numeric_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
        corr_matrix = self.df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
        axes[0, 1].set_title('Feature Correlation Matrix')
        
        # Pairplot for key features
        axes[1, 0].scatter(self.df['PetalLengthCm'], self.df['PetalWidthCm'], 
                          c=pd.Categorical(self.df['Species']).codes, cmap='viridis', alpha=0.7)
        axes[1, 0].set_xlabel('Petal Length (cm)')
        axes[1, 0].set_ylabel('Petal Width (cm)')
        axes[1, 0].set_title('Petal Length vs Width')
        
        # Feature distributions
        self.df[numeric_cols].hist(bins=20, ax=axes[1, 1], alpha=0.7)
        axes[1, 1].set_title('Feature Distributions')
        
        plt.tight_layout()
        plt.show()
        
        # Detailed pairplot by species
        fig, ax = plt.subplots(figsize=(12, 8))
        species_colors = {'Iris-setosa': 'red', 'Iris-versicolor': 'blue', 'Iris-virginica': 'green'}
        
        for species in self.df['Species'].unique():
            species_data = self.df[self.df['Species'] == species]
            ax.scatter(species_data['PetalLengthCm'], species_data['PetalWidthCm'], 
                      c=species_colors[species], label=species, alpha=0.7, s=50)
        
        ax.set_xlabel('Petal Length (cm)')
        ax.set_ylabel('Petal Width (cm)')
        ax.set_title('Iris Species Classification - Petal Measurements')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.show()
    
    def preprocess_data(self, test_size=0.2, random_state=42, scale_features=True):
        """Prepare data for training"""
        print("\n🔧 Preprocessing Data...")
        
        # Prepare features and target
        feature_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
        X = self.df[feature_cols].values
        
        # Encode species to numerical values
        species_mapping = {'Iris-setosa': 0, 'Iris-versicolor': 1, 'Iris-virginica': 2}
        y = self.df['Species'].map(species_mapping).values
        
        self.feature_names = feature_cols
        self.target_names = ['Setosa', 'Versicolor', 'Virginica']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features if requested
        if scale_features:
            self.scaler = StandardScaler()
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)
            print("✅ Features scaled using StandardScaler")
        
        print(f"Training set size: {X_train.shape[0]} samples")
        print(f"Test set size: {X_test.shape[0]} samples")
        
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        
        return X_train, X_test, y_train, y_test
    
    def train_model(self, max_iter=1000, random_state=42):
        """Train the logistic regression model"""
        print("\n🤖 Training Logistic Regression Model...")
        print("Using One-vs-Rest strategy for multi-class classification")
        
        # Initialize and train the model
        # The solver 'lbfgs' is good for small datasets
        # multi_class='ovr' explicitly uses One-vs-Rest strategy
        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            multi_class='ovr',  # One-vs-Rest as explained in the mathematical theory
            solver='lbfgs'
        )
        
        # Fit the model
        self.model.fit(self.X_train, self.y_train)
        
        print("✅ Model training completed!")
        print(f"Number of iterations: {self.model.n_iter_}")
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate the trained model"""
        print("\n📊 Model Evaluation...")
        
        # Make predictions
        y_train_pred = self.model.predict(self.X_train)
        y_test_pred = self.model.predict(self.X_test)
        
        # Calculate accuracies
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        test_accuracy = accuracy_score(self.y_test, y_test_pred)
        
        print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        # Detailed classification report
        print(f"\nDetailed Classification Report:")
        print(classification_report(self.y_test, y_test_pred, target_names=self.target_names))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.target_names, yticklabels=self.target_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.show()
        
        return train_accuracy, test_accuracy
    
    def analyze_feature_importance(self):
        """Analyze feature importance from the model coefficients"""
        print("\n🔍 Feature Importance Analysis...")
        
        # Get coefficients for each class (One-vs-Rest)
        coefficients = self.model.coef_
        
        # Create a comprehensive analysis
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Coefficient heatmap
        coef_df = pd.DataFrame(coefficients.T, 
                              index=self.feature_names, 
                              columns=self.target_names)
        
        sns.heatmap(coef_df, annot=True, cmap='RdBu_r', center=0, ax=axes[0])
        axes[0].set_title('Feature Coefficients for Each Class\n(One-vs-Rest)')
        axes[0].set_xlabel('Species (vs Others)')
        
        # Plot 2: Feature importance (absolute values)
        feature_importance = np.abs(coefficients).mean(axis=0)
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=True)
        
        axes[1].barh(importance_df['Feature'], importance_df['Importance'])
        axes[1].set_title('Average Feature Importance\n(Absolute Coefficient Values)')
        axes[1].set_xlabel('Importance')
        
        plt.tight_layout()
        plt.show()
        
        # Print coefficient interpretation
        print("\nCoefficient Interpretation (One-vs-Rest):")
        for i, class_name in enumerate(self.target_names):
            print(f"\n{class_name} vs Others:")
            for j, feature in enumerate(self.feature_names):
                coef = coefficients[i, j]
                direction = "increases" if coef > 0 else "decreases"
                print(f"  {feature}: {coef:.4f} - {direction} probability of {class_name}")
    
    def predict_new_sample(self, sepal_length, sepal_width, petal_length, petal_width):
        """Make prediction for a new flower sample"""
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
        
        # Prepare the input
        sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        
        # Scale if scaler was used
        if self.scaler is not None:
            sample = self.scaler.transform(sample)
        
        # Make prediction
        prediction = self.model.predict(sample)[0]
        probabilities = self.model.predict_proba(sample)[0]
        
        # Display results
        print(f"\n🌸 Prediction for new sample:")
        print(f"Input: Sepal({sepal_length}, {sepal_width}), Petal({petal_length}, {petal_width})")
        print(f"Predicted Species: {self.target_names[prediction]}")
        print(f"Confidence Scores:")
        for i, prob in enumerate(probabilities):
            print(f"  {self.target_names[i]}: {prob:.4f} ({prob*100:.2f}%)")
        
        return prediction, probabilities
    
    def demonstrate_mathematical_concepts(self):
        """Demonstrate the mathematical concepts with actual model parameters"""
        print("\n🧮 Mathematical Insights from Trained Model:")
        
        # Model parameters
        print(f"Intercepts (w₀): {self.model.intercept_}")
        print(f"Coefficients (w₁, w₂, w₃, w₄):")
        for i, class_name in enumerate(self.target_names):
            print(f"  {class_name}: {self.model.coef_[i]}")
        
        # Decision boundaries
        print(f"\nDecision Boundaries (where wᵀx = 0):")
        print("The model creates hyperplanes separating each class from others")
        
        # Example calculation
        sample = self.X_test[0:1]  # Take first test sample
        print(f"\nExample Sigmoid Calculation for test sample:")
        
        # Manual calculation of decision function (z = wᵀx + w₀)
        decision_scores = self.model.decision_function(sample)
        probabilities = self.model.predict_proba(sample)
        
        print(f"Linear combinations (z = wᵀx + w₀): {decision_scores[0]}")
        print(f"After sigmoid transformation: {probabilities[0]}")
        print(f"Note: In One-vs-Rest, probabilities don't necessarily sum to 1")


def main():
    """Main execution function"""
    print("🚀 Iris Species Classification with Logistic Regression")
    print("=" * 60)
    
    # Initialize classifier
    classifier = IrisClassifier()
    
    # Step 1: Load and explore data
    classifier.load_and_explore_data()
    
    # Step 2: Visualize data
    classifier.visualize_data()
    
    # Step 3: Preprocess data
    classifier.preprocess_data(scale_features=True)
    
    # Step 4: Train model
    classifier.train_model()
    
    # Step 5: Evaluate model
    classifier.evaluate_model()
    
    # Step 6: Analyze feature importance
    classifier.analyze_feature_importance()
    
    # Step 7: Mathematical insights
    classifier.demonstrate_mathematical_concepts()
    
    # Step 8: Interactive prediction
    print("\n" + "="*60)
    print("🎯 Test the Model with New Samples:")
    
    # Test with known examples from different species
    test_samples = [
        (5.1, 3.5, 1.4, 0.2),  # Typical Setosa
        (6.0, 3.0, 4.5, 1.5),  # Typical Versicolor  
        (6.5, 3.0, 5.8, 2.2),  # Typical Virginica
    ]
    
    for sample in test_samples:
        classifier.predict_new_sample(*sample)
    
    print("\n✅ Analysis Complete!")
    print("The model successfully demonstrates logistic regression with sigmoid function")
    print("for multi-class classification using One-vs-Rest strategy.")

if __name__ == "__main__":
    main()