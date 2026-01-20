"""
Model Training and Evaluation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for Docker
import seaborn as sns
import time
import os
import json
from typing import Dict, Tuple, Any, List, Optional

# Feature names for importance plots
FEATURE_COLS = [
    'amount', 'sender_account_age_days', 'receiver_account_age_days',
    'sender_transaction_count_30d', 'receiver_transaction_count_30d',
    'sender_avg_transaction_amount', 'is_international', 'is_high_risk_country',
    'time_since_last_transaction_hrs', 'transaction_hour', 'transaction_day_of_week',
    'amount_deviation_from_avg', 'is_round_amount'
]


def get_model_instance(model_name: str):
    """
    Get a fresh model instance by name.
    
    Supported models:
    - logistic_regression: Logistic Regression
    - random_forest: Random Forest
    - xgboost: XGBoost
    - gradient_boosting: Gradient Boosting (sklearn)
    - svm: Support Vector Machine
    - knn: K-Nearest Neighbors
    - lightgbm: LightGBM
    """
    model_map = {
        'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
        'random_forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'xgboost': XGBClassifier(n_estimators=100, max_depth=6, random_state=42, eval_metric='logloss', verbosity=0),
        'gradient_boosting': GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=42),
        'svm': SVC(kernel='rbf', probability=True, random_state=42),
        'knn': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'lightgbm': LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, verbosity=-1, force_col_wise=True)
    }
    
    if model_name not in model_map:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(model_map.keys())}")
    
    return model_map[model_name]


def get_feature_importance(model, model_name: str, feature_names: List[str]) -> Optional[Dict[str, float]]:
    """
    Extract feature importance from a trained model.
    Returns dict mapping feature name to importance score.
    """
    importance = None
    
    if model_name in ['random_forest', 'gradient_boosting', 'xgboost', 'lightgbm']:
        importance = model.feature_importances_
    elif model_name == 'logistic_regression':
        # Use absolute coefficients as importance
        importance = np.abs(model.coef_[0])
    elif model_name in ['svm', 'knn']:
        # These don't have native feature importance
        return None
    
    if importance is not None:
        return {name: float(imp) for name, imp in zip(feature_names, importance)}
    return None


def save_feature_importance_plot(
    importance_dict: Dict[str, float],
    model_name: str,
    sample_size: int,
    strategy: str,
    output_dir: str
):
    """
    Save a feature importance bar chart as PNG.
    """
    if importance_dict is None:
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Sort by importance
    sorted_items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
    features = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(features)))
    bars = ax.barh(features, values, color=colors)
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Feature Importance: {model_name.upper()}\n(Strategy: {strategy}, Sample: {sample_size:,})')
    ax.invert_yaxis()  # Highest at top
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{val:.4f}', va='center', fontsize=8)
    
    plt.tight_layout()
    
    filename = f"feature_importance_{model_name}_{strategy}_{sample_size}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return filepath


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    iteration: int,
    strategy: str,
    training_samples: int,
    metrics: Dict,
    output_dir: str
):
    """
    Save a labeled confusion matrix as PNG with metrics annotation.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'],
                ax=ax, cbar=True)
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    
    title = f'Confusion Matrix: {model_name.upper()}\n'
    title += f'Iteration: {iteration} | Strategy: {strategy} | Samples: {training_samples:,}'
    ax.set_title(title, fontsize=11)
    
    # Add metrics as text box
    tn, fp, fn, tp = cm.ravel()
    metrics_text = (
        f"TP: {tp}  FP: {fp}\n"
        f"FN: {fn}  TN: {tn}\n"
        f"─────────────\n"
        f"Precision: {metrics.get('precision', 0):.4f}\n"
        f"Recall: {metrics.get('recall', 0):.4f}\n"
        f"F1 Score: {metrics.get('f1_score', 0):.4f}\n"
        f"ROC-AUC: {metrics.get('roc_auc', 0):.4f}"
    )
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(1.35, 0.5, metrics_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='center', bbox=props, family='monospace')
    
    plt.tight_layout()
    
    filename = f"confusion_matrix_{model_name}_{strategy}_iter{iteration}.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return filepath


class ModelTrainer:
    """Train and evaluate models with different sampling strategies"""
    
    def __init__(self, results_path: str = "/app/results"):
        self.scaler = StandardScaler()
        self.results_path = results_path
        self.all_models = [
            'logistic_regression',
            'random_forest', 
            'xgboost',
            'gradient_boosting',
            'svm',
            'knn',
            'lightgbm'
        ]
    
    def train_and_evaluate(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'xgboost',
        iteration: int = 0,
        strategy: str = 'unknown',
        save_visualizations: bool = True
    ) -> Tuple[Dict[str, Any], Any]:
        """
        Train model and evaluate on test set
        Returns comprehensive metrics plus feature importance and confusion matrix.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            model_name: Name of model to use
            iteration: Iteration number (for confusion matrix plots)
            strategy: Sampling strategy name
            save_visualizations: Whether to save plots
            
        Returns:
            Tuple of (metrics dict, trained model)
        """
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Get model instance
        model = get_model_instance(model_name)
        
        # Train with timing
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        training_time = time.time() - start_time
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'training_time_seconds': round(training_time, 3),
            'accuracy': round(accuracy_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
            'f1_score': round(f1_score(y_test, y_pred, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_test, y_proba), 4),
            'average_precision': round(average_precision_score(y_test, y_proba), 4),
            'iteration': iteration,
            'sampling_strategy': strategy
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['true_negatives'] = int(cm[0, 0])
        metrics['false_positives'] = int(cm[0, 1])
        metrics['false_negatives'] = int(cm[1, 0])
        metrics['true_positives'] = int(cm[1, 1])
        
        # Feature importance
        feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else FEATURE_COLS
        importance = get_feature_importance(model, model_name, feature_names)
        metrics['feature_importance'] = importance
        
        # Save visualizations if requested
        if save_visualizations:
            # Save feature importance plot
            if importance is not None:
                fi_path = save_feature_importance_plot(
                    importance, model_name, len(X_train), strategy,
                    os.path.join(self.results_path, 'feature_importance')
                )
                metrics['feature_importance_plot'] = fi_path
            
            # Save confusion matrix plot
            cm_path = save_confusion_matrix_plot(
                cm, model_name, iteration, strategy, len(X_train), metrics,
                os.path.join(self.results_path, 'confusion_matrices')
            )
            metrics['confusion_matrix_plot'] = cm_path
        
        # Store predictions for later analysis
        metrics['predictions'] = {
            'y_true': y_test.tolist(),
            'y_pred': y_pred.tolist(),
            'y_proba': y_proba.tolist()
        }
        
        return metrics, model
    
    def train_all_models(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        strategy: str = 'unknown',
        models_to_train: Optional[List[str]] = None,
        save_visualizations: bool = True
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train all models and return results.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            strategy: Sampling strategy name
            models_to_train: List of model names or None for all
            save_visualizations: Whether to save plots
            
        Returns:
            Dict mapping model name to metrics
        """
        if models_to_train is None:
            models_to_train = self.all_models
        
        results = {}
        for model_name in models_to_train:
            print(f"  Training {model_name}...")
            metrics, _ = self.train_and_evaluate(
                X_train, y_train, X_test, y_test,
                model_name=model_name,
                iteration=0,
                strategy=strategy,
                save_visualizations=save_visualizations
            )
            results[model_name] = metrics
        
        return results
    
    def run_sampling_comparison(
        self,
        sampling_results: Dict[str, Tuple[pd.DataFrame, pd.Series]],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = 'xgboost',
        sample_size: int = 0,
        all_models: bool = False
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Run model training for each sampling strategy and compare results
        
        Args:
            sampling_results: Dictionary of sampling strategy name to (X, y) tuples
            X_test: Test features
            y_test: Test labels
            model_name: Model to use for training (if all_models=False)
            sample_size: Sample size for labeling
            all_models: If True, train all 7 models; otherwise just model_name
            
        Returns:
            Tuple of (summary DataFrame, detailed results dict)
        """
        
        models_to_train = self.all_models if all_models else [model_name]
        all_results = []
        detailed_results = {}
        
        for strategy_name, (X_train, y_train) in sampling_results.items():
            print(f"\nTraining with {strategy_name} strategy...")
            detailed_results[strategy_name] = {}
            
            for m_name in models_to_train:
                print(f"  Model: {m_name}")
                
                metrics, model = self.train_and_evaluate(
                    X_train, y_train, X_test, y_test, 
                    model_name=m_name,
                    iteration=0,
                    strategy=strategy_name,
                    save_visualizations=True
                )
                
                metrics['sampling_strategy'] = strategy_name
                metrics['sample_size'] = sample_size
                all_results.append(metrics)
                detailed_results[strategy_name][m_name] = metrics
                
                print(f"    F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # Create summary dataframe
        summary_cols = [
            'model_name', 'sampling_strategy', 'sample_size', 'training_samples', 
            'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 
            'average_precision', 'training_time_seconds',
            'true_positives', 'true_negatives', 'false_positives', 'false_negatives'
        ]
        
        summary_df = pd.DataFrame(all_results)
        # Ensure all columns exist
        for col in summary_cols:
            if col not in summary_df.columns:
                summary_df[col] = None
        summary_df = summary_df[[c for c in summary_cols if c in summary_df.columns]]
        
        return summary_df, detailed_results


def save_metrics_to_files(results: List[Dict], output_dir: str, prefix: str = "metrics"):
    """
    Save structured metrics to CSV and JSON files.
    
    Args:
        results: List of metric dictionaries
        output_dir: Output directory
        prefix: Filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean metrics (remove large prediction arrays for CSV/JSON)
    clean_results = []
    for r in results:
        clean_r = {k: v for k, v in r.items() 
                   if k not in ['predictions', 'feature_importance', 
                               'feature_importance_plot', 'confusion_matrix_plot']}
        clean_results.append(clean_r)
    
    # Save CSV
    df = pd.DataFrame(clean_results)
    csv_path = os.path.join(output_dir, f"{prefix}.csv")
    df.to_csv(csv_path, index=False)
    
    # Save JSON (include feature importance)
    json_results = []
    for r in results:
        json_r = {k: v for k, v in r.items() if k != 'predictions'}
        json_results.append(json_r)
    
    json_path = os.path.join(output_dir, f"{prefix}.json")
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    
    print(f"  Saved: {csv_path}")
    print(f"  Saved: {json_path}")
    
    return csv_path, json_path
