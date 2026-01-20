"""
Utility functions for ML Pipeline
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
import json
import os


def save_results_to_json(results: Dict[str, Any], filepath: str):
    """
    Save results dictionary to JSON file
    
    Args:
        results: Dictionary to save
        filepath: Path to output file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {filepath}")


def load_results_from_json(filepath: str) -> Dict[str, Any]:
    """
    Load results dictionary from JSON file
    
    Args:
        filepath: Path to input file
        
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def print_confusion_matrix(cm: np.ndarray, labels: list = None):
    """
    Pretty print a confusion matrix
    
    Args:
        cm: Confusion matrix array
        labels: Optional class labels
    """
    if labels is None:
        labels = ['Normal', 'Laundered']
    
    print("\nConfusion Matrix:")
    print(f"{'':15} {'Predicted':^20}")
    print(f"{'':15} {labels[0]:^10} {labels[1]:^10}")
    print(f"{'Actual ' + labels[0]:15} {cm[0,0]:^10} {cm[0,1]:^10}")
    print(f"{'Actual ' + labels[1]:15} {cm[1,0]:^10} {cm[1,1]:^10}")


def calculate_cost_savings(
    active_learning_results: pd.DataFrame,
    random_results: pd.DataFrame,
    target_f1: float = 0.7,
    cost_per_sample: float = 10.0
) -> Dict[str, float]:
    """
    Calculate cost savings of active learning vs random sampling
    
    Args:
        active_learning_results: Results from active learning
        random_results: Results from random sampling
        target_f1: Target F1 score to achieve
        cost_per_sample: Cost to label each sample
        
    Returns:
        Dictionary with cost analysis
    """
    # Find samples needed to reach target F1
    al_samples = None
    random_samples = None
    
    for _, row in active_learning_results.iterrows():
        if row['f1_score'] >= target_f1 and al_samples is None:
            al_samples = row['training_samples']
    
    for _, row in random_results.iterrows():
        if row['f1_score'] >= target_f1 and random_samples is None:
            random_samples = row['training_samples']
    
    if al_samples is None or random_samples is None:
        return {
            'error': 'Target F1 not reached',
            'target_f1': target_f1
        }
    
    savings = (random_samples - al_samples) * cost_per_sample
    pct_reduction = (random_samples - al_samples) / random_samples * 100
    
    return {
        'target_f1': target_f1,
        'al_samples_needed': int(al_samples),
        'random_samples_needed': int(random_samples),
        'samples_saved': int(random_samples - al_samples),
        'cost_per_sample': cost_per_sample,
        'total_savings': savings,
        'pct_reduction': round(pct_reduction, 1)
    }
