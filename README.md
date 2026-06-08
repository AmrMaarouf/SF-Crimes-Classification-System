# SF-Crimes-Classification-System
Crime classifier built on the San Francisco Classification dataset (870K records, 39 classes). Implements four models: Neural Network, SVM, Decision Tree, and Logistic Regression.

## Key Features
- PCA for dimensionality reduction and feature selection
- Handles severe class imbalance (largest class: 174K samples, smallest: 6samples)
- Optuna hyperparameter tuning with SQLite-base crash recovery, allowing interrupted trials to resume without data loss
- Achieved 28% accuracy vs 2.6% random baseline

## Dataset
San Francisco Crime Classification dataset from kaggle: https://www.kaggle.com/c/sf-crime

## Usage
Run 'All_Tuning_Resumable' to train the models, Saved models and results will be generated locally.
