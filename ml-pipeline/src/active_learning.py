"""
Active Learning with Uncertainty Sampling
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
from typing import Tuple, List, Dict, Optional
import time
import os
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns

# Import model utilities from model_training
from model_training import (
    get_model_instance, 
    get_feature_importance, 
    save_confusion_matrix_plot,
    save_feature_importance_plot,
    FEATURE_COLS
)


class ActiveLearner:
    """
    Active Learning implementation using uncertainty sampling
    
    The core idea: instead of randomly selecting training samples,
    use the model's own uncertainty to select the most informative
    samples for labeling and training.
    """
    
    def __init__(self, df: pd.DataFrame, target_col: str = 'is_laundered', 
                 results_path: str = "/app/results"):
        """
        Initialize the Active Learner
        
        Args:
            df: Full dataset DataFrame
            target_col: Name of the target column
            results_path: Path to save results
        """
        self.df = df.copy()
        self.target_col = target_col
        self.results_path = results_path
        self.feature_cols = FEATURE_COLS
        self.scaler = StandardScaler()
        self.iteration_results = []
        self.uncertainty_history = []
        self.confusion_matrix_history = []  # Track confusion matrices per iteration
        
        # Supported models for active learning
        self.supported_models = [
            'logistic_regression',
            'random_forest',
            'xgboost',
            'gradient_boosting',
            'lightgbm'
        ]
        # Note: SVM and KNN are slower for active learning loops
        
    def calculate_entropy(self, probabilities: np.ndarray) -> np.ndarray:
        """
        Calculate prediction entropy (uncertainty measure)
        Higher entropy = more uncertain
        
        For binary classification:
        H(p) = -p*log2(p) - (1-p)*log2(1-p)
        
        Maximum entropy (1.0) occurs when p = 0.5
        Minimum entropy (0.0) occurs when p = 0 or p = 1
        
        Args:
            probabilities: Array of prediction probabilities for positive class
            
        Returns:
            Array of entropy values
        """
        # Avoid log(0)
        probabilities = np.clip(probabilities, 1e-10, 1 - 1e-10)
        
        # Binary classification entropy
        entropy = -(
            probabilities * np.log2(probabilities) + 
            (1 - probabilities) * np.log2(1 - probabilities)
        )
        
        return entropy
    
    def get_most_uncertain_samples(
        self, 
        model, 
        X_pool: pd.DataFrame, 
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get indices of most uncertain samples in the pool
        
        Args:
            model: Trained model with predict_proba method
            X_pool: Pool of unlabeled features
            n_samples: Number of samples to select
            
        Returns:
            Tuple of (selected indices, all entropy values)
        """
        # Scale features
        X_pool_scaled = self.scaler.transform(X_pool)
        
        # Get prediction probabilities
        probabilities = model.predict_proba(X_pool_scaled)[:, 1]
        
        # Calculate entropy
        entropy = self.calculate_entropy(probabilities)
        
        # Get indices of highest entropy samples
        uncertain_indices = np.argsort(entropy)[-n_samples:]
        
        return uncertain_indices, entropy
    
    def run_active_learning_loop(
        self,
        initial_sample_size: int = 5000,
        samples_per_iteration: int = 2000,
        n_iterations: int = 10,
        test_size: float = 0.2,
        model_name: str = 'xgboost',
        save_confusion_matrices: bool = True
    ) -> pd.DataFrame:
        """
        Run the active learning loop
        
        Args:
            initial_sample_size: Size of initial training set
            samples_per_iteration: Samples to add each iteration
            n_iterations: Number of active learning iterations
            test_size: Fraction of data to hold out for testing
            model_name: Model to use for active learning
            save_confusion_matrices: Whether to save confusion matrix per iteration
            
        Returns:
            DataFrame with iteration-by-iteration results
        """
        
        print(f"\nStarting Active Learning with {model_name}")
        print(f"  Initial sample: {initial_sample_size:,}")
        print(f"  Samples per iteration: {samples_per_iteration:,}")
        print(f"  Iterations: {n_iterations}")
        
        # Split into train pool and test set
        train_pool, test_data = train_test_split(
            self.df,
            test_size=test_size,
            stratify=self.df[self.target_col],
            random_state=42
        )
        
        X_test = test_data[self.feature_cols]
        y_test = test_data[self.target_col]
        
        # Initial random sample (stratified)
        initial_sample, remaining_pool = train_test_split(
            train_pool,
            train_size=initial_sample_size,
            stratify=train_pool[self.target_col],
            random_state=42
        )
        
        # Current training set
        current_train = initial_sample.copy()
        pool = remaining_pool.copy()
        
        results = []
        
        # Initial model (Iteration 0)
        print(f"\n--- Iteration 0 (Initial) ---")
        model, metrics = self._train_and_evaluate(
            current_train, X_test, y_test, 
            model_name=model_name, 
            iteration=0,
            save_cm=save_confusion_matrices
        )
        metrics['iteration'] = 0
        metrics['training_samples'] = len(current_train)
        metrics['pool_remaining'] = len(pool)
        metrics['sampling_method'] = 'initial_stratified'
        metrics['model_name'] = model_name
        results.append(metrics)
        
        print(f"  Training samples: {len(current_train):,}")
        print(f"  F1 Score: {metrics['f1_score']:.4f}")
        print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        
        # Active learning iterations
        for iteration in range(1, n_iterations + 1):
            print(f"\n--- Iteration {iteration} ---")
            
            if len(pool) < samples_per_iteration:
                print("  Pool exhausted!")
                break
            
            # Get most uncertain samples
            X_pool = pool[self.feature_cols]
            uncertain_indices, entropy = self.get_most_uncertain_samples(
                model, X_pool, samples_per_iteration
            )
            
            # Store uncertainty data for visualization
            self._store_uncertainty_data(pool, entropy, iteration)
            
            # Add uncertain samples to training set
            uncertain_samples = pool.iloc[uncertain_indices]
            current_train = pd.concat([current_train, uncertain_samples], ignore_index=True)
            
            # Remove from pool
            pool = pool.drop(pool.index[uncertain_indices]).reset_index(drop=True)
            
            # Retrain model
            model, metrics = self._train_and_evaluate(
                current_train, X_test, y_test,
                model_name=model_name,
                iteration=iteration,
                save_cm=save_confusion_matrices
            )
            metrics['iteration'] = iteration
            metrics['training_samples'] = len(current_train)
            metrics['pool_remaining'] = len(pool)
            metrics['sampling_method'] = 'uncertainty'
            metrics['model_name'] = model_name
            metrics['avg_entropy_selected'] = float(entropy[uncertain_indices].mean())
            results.append(metrics)
            
            print(f"  Training samples: {len(current_train):,}")
            print(f"  Avg entropy of selected: {metrics['avg_entropy_selected']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
            print(f"  ROC AUC: {metrics['roc_auc']:.4f}")
        
        # Also run random sampling comparison
        print("\n--- Random Sampling Comparison ---")
        random_results = self._run_random_baseline(
            train_pool, X_test, y_test, 
            initial_sample_size, samples_per_iteration, n_iterations,
            model_name=model_name,
            save_cm=save_confusion_matrices
        )
        
        self.iteration_results = results
        self.random_results = random_results
        
        # Combine results
        results_df = pd.DataFrame(results)
        random_df = pd.DataFrame(random_results)
        random_df['sampling_method'] = 'random_baseline'
        random_df['model_name'] = model_name
        
        combined = pd.concat([results_df, random_df], ignore_index=True)
        
        # Save confusion matrix summary
        if save_confusion_matrices:
            self._save_confusion_matrix_summary()
        
        return combined
    
    def _train_and_evaluate(
        self, 
        train_data: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'xgboost',
        iteration: int = 0,
        save_cm: bool = True
    ) -> Tuple[object, Dict]:
        """
        Train model and return metrics
        
        Args:
            train_data: Training DataFrame
            X_test: Test features
            y_test: Test labels
            model_name: Model to use
            iteration: Current iteration number
            save_cm: Whether to save confusion matrix plot
            
        Returns:
            Tuple of (trained model, metrics dict)
        """
        
        X_train = train_data[self.feature_cols]
        y_train = train_data[self.target_col]
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Get model instance
        model = get_model_instance(model_name)
        
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'f1_score': round(f1_score(y_test, y_pred), 4),
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'precision': round(precision_score(y_test, y_pred), 4),
            'recall': round(recall_score(y_test, y_pred), 4),
            'training_time': round(training_time, 3),
            'class_1_in_train': int((y_train == 1).sum()),
            'class_1_ratio': round((y_train == 1).mean(), 4),
            'confusion_matrix': cm.tolist(),
            'true_positives': int(cm[1, 1]),
            'true_negatives': int(cm[0, 0]),
            'false_positives': int(cm[0, 1]),
            'false_negatives': int(cm[1, 0])
        }
        
        # Store confusion matrix data
        cm_record = {
            'iteration': iteration,
            'model_name': model_name,
            'sampling_method': 'uncertainty' if iteration > 0 else 'initial_stratified',
            'training_samples': len(X_train),
            'tp': int(cm[1, 1]),
            'tn': int(cm[0, 0]),
            'fp': int(cm[0, 1]),
            'fn': int(cm[1, 0]),
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1_score'],
            'roc_auc': metrics['roc_auc']
        }
        self.confusion_matrix_history.append(cm_record)
        
        # Save confusion matrix plot
        if save_cm:
            cm_dir = os.path.join(self.results_path, 'confusion_matrices', 'active_learning')
            strategy = 'uncertainty' if iteration > 0 else 'initial'
            cm_path = save_confusion_matrix_plot(
                cm, model_name, iteration, strategy, len(X_train), metrics, cm_dir
            )
            metrics['confusion_matrix_plot'] = cm_path
        
        # Get feature importance
        importance = get_feature_importance(model, model_name, self.feature_cols)
        metrics['feature_importance'] = importance
        
        return model, metrics
    
    def _run_random_baseline(
        self,
        train_pool: pd.DataFrame,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        initial_size: int,
        samples_per_iter: int,
        n_iterations: int,
        model_name: str = 'xgboost',
        save_cm: bool = True
    ) -> List[Dict]:
        """
        Run random sampling baseline for comparison
        
        Args:
            train_pool: Pool of training data
            X_test: Test features
            y_test: Test labels
            initial_size: Initial sample size
            samples_per_iter: Samples to add per iteration
            n_iterations: Number of iterations
            model_name: Model to use
            save_cm: Whether to save confusion matrix plots
            
        Returns:
            List of metrics dicts per iteration
        """
        
        results = []
        pool = train_pool.copy()
        
        for iteration in range(n_iterations + 1):
            sample_size = initial_size + (iteration * samples_per_iter)
            
            if sample_size > len(pool):
                break
            
            # Random sample
            sample = pool.sample(n=sample_size, random_state=42)
            
            _, metrics = self._train_and_evaluate(
                sample, X_test, y_test, 
                model_name=model_name,
                iteration=iteration,
                save_cm=save_cm
            )
            metrics['iteration'] = iteration
            metrics['training_samples'] = sample_size
            results.append(metrics)
            
            print(f"  Random baseline - Iter {iteration}: F1={metrics['f1_score']:.4f}, AUC={metrics['roc_auc']:.4f}")
        
        return results
    
    def _save_confusion_matrix_summary(self):
        """Save confusion matrix history to CSV and JSON files."""
        if not self.confusion_matrix_history:
            return
        
        cm_dir = os.path.join(self.results_path, 'confusion_matrices')
        os.makedirs(cm_dir, exist_ok=True)
        
        # Save CSV
        df = pd.DataFrame(self.confusion_matrix_history)
        csv_path = os.path.join(cm_dir, 'confusion_matrix_summary.csv')
        df.to_csv(csv_path, index=False)
        print(f"  Confusion matrix summary saved to {csv_path}")
        
        # Save JSON
        json_path = os.path.join(cm_dir, 'confusion_matrix_summary.json')
        with open(json_path, 'w') as f:
            json.dump(self.confusion_matrix_history, f, indent=2)
        print(f"  Confusion matrix summary saved to {json_path}")
    
    def _store_uncertainty_data(
        self, 
        pool: pd.DataFrame, 
        entropy: np.ndarray, 
        iteration: int
    ):
        """
        Store uncertainty data for visualization
        
        Args:
            pool: Current pool DataFrame
            entropy: Entropy values for all pool samples
            iteration: Current iteration number
        """
        
        # Sample for visualization (too many points otherwise)
        sample_size = min(10000, len(pool))
        sample_indices = np.random.choice(len(pool), size=sample_size, replace=False)
        
        viz_data = pool.iloc[sample_indices][self.feature_cols].copy()
        viz_data['entropy'] = entropy[sample_indices]
        viz_data['iteration'] = iteration
        
        self.uncertainty_history.append(viz_data)
    
    def get_uncertainty_visualization_data(self) -> pd.DataFrame:
        """
        Get combined uncertainty data for visualization
        
        Returns:
            DataFrame with all uncertainty history
        """
        if not self.uncertainty_history:
            return pd.DataFrame()
        return pd.concat(self.uncertainty_history, ignore_index=True)
