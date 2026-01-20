"""
Run all sampling experiments and save results
"""

import sys
sys.path.append('/app/src')

import pandas as pd
import json
import os
from sampling_strategies import SamplingStrategies, compare_sample_distributions
from model_training import ModelTrainer, save_metrics_to_files
from active_learning import ActiveLearner

# Paths
DATA_PATH = "/app/data/transactions.parquet"
RESULTS_PATH = "/app/results"

# Models to train in experiments
ALL_MODELS = [
    'logistic_regression',
    'random_forest',
    'xgboost',
    'gradient_boosting',
    'lightgbm'
]
# Note: SVM and KNN excluded by default due to longer training time


def run_part1_experiments(train_all_models: bool = True):
    """Part 1: Sampling Strategy Comparison with Multiple Models"""
    
    print("="*60)
    print("PART 1: SAMPLING STRATEGY COMPARISON")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df):,} records")
    
    # Initialize
    sampler = SamplingStrategies(df)
    trainer = ModelTrainer(results_path=RESULTS_PATH)
    
    # Get test set (held out from all experiments)
    X_test, y_test = sampler.get_full_test_set(test_size=0.2)
    print(f"Test set: {len(X_test):,} samples")
    
    # Sample sizes to compare
    sample_sizes = [10000, 50000, 100000]
    
    all_results = []
    all_detailed_results = []
    
    for sample_size in sample_sizes:
        print(f"\n{'='*40}")
        print(f"Sample Size: {sample_size:,}")
        print(f"{'='*40}")
        
        # Generate samples with different strategies
        sampling_results = {
            'random': sampler.random_sampling(sample_size),
            'stratified': sampler.stratified_sampling(sample_size),
            'cluster_based': sampler.cluster_based_sampling(sample_size)
        }
        
        # Compare distributions
        dist_comparison = compare_sample_distributions(sampling_results)
        print("\nSample Distributions:")
        print(dist_comparison.to_string(index=False))
        
        # Train and evaluate models
        summary_df, detailed_results = trainer.run_sampling_comparison(
            sampling_results, X_test, y_test, 
            model_name='xgboost',  # Primary model
            sample_size=sample_size,
            all_models=train_all_models
        )
        
        # Add sample size to results
        summary_df['sample_size'] = sample_size
        all_results.append(summary_df)
        
        # Collect detailed results for this sample size
        for strategy, model_results in detailed_results.items():
            for model_name, metrics in model_results.items():
                detail_entry = metrics.copy()
                detail_entry['sample_size'] = sample_size
                all_detailed_results.append(detail_entry)
        
        # Save detailed results per sample size
        detailed_path = f"{RESULTS_PATH}/part1_detailed_{sample_size}.json"
        serializable_results = {}
        for strategy in detailed_results:
            serializable_results[strategy] = {}
            for model_name, metrics in detailed_results[strategy].items():
                # Remove large arrays for JSON
                clean_metrics = {k: v for k, v in metrics.items() 
                               if k not in ['predictions']}
                serializable_results[strategy][model_name] = clean_metrics
        
        with open(detailed_path, 'w') as f:
            json.dump(serializable_results, f, indent=2, default=str)
        print(f"\nDetailed results saved to {detailed_path}")
    
    # Combine all results
    final_results = pd.concat(all_results, ignore_index=True)
    summary_path = f"{RESULTS_PATH}/part1_summary.csv"
    final_results.to_csv(summary_path, index=False)
    
    # Also save full summary as JSON
    json_summary_path = f"{RESULTS_PATH}/part1_summary.json"
    final_results.to_json(json_summary_path, orient='records', indent=2)
    
    print("\n" + "="*60)
    print("PART 1 RESULTS SUMMARY")
    print("="*60)
    print(f"\nTrained {len(ALL_MODELS) if train_all_models else 1} models × 3 strategies × {len(sample_sizes)} sample sizes")
    print(f"\nSummary saved to {summary_path}")
    print(f"JSON saved to {json_summary_path}")
    
    # Feature importance summary
    fi_dir = os.path.join(RESULTS_PATH, 'feature_importance')
    if os.path.exists(fi_dir):
        fi_files = [f for f in os.listdir(fi_dir) if f.endswith('.png')]
        print(f"Feature importance plots: {len(fi_files)} files in {fi_dir}")
    
    # Confusion matrix summary
    cm_dir = os.path.join(RESULTS_PATH, 'confusion_matrices')
    if os.path.exists(cm_dir):
        cm_files = [f for f in os.listdir(cm_dir) if f.endswith('.png')]
        print(f"Confusion matrix plots: {len(cm_files)} files in {cm_dir}")
    
    return final_results


def run_part2_experiments(models_to_run: list = None):
    """Part 2: Active Learning with Uncertainty Sampling - Multiple Models"""
    
    print("\n" + "="*60)
    print("PART 2: ACTIVE LEARNING WITH UNCERTAINTY SAMPLING")
    print("="*60)
    
    if models_to_run is None:
        models_to_run = ['xgboost']  # Default to just XGBoost for speed
    
    # Load data
    print("\nLoading data...")
    df = pd.read_parquet(DATA_PATH)
    print(f"Loaded {len(df):,} records")
    
    all_results = []
    
    for model_name in models_to_run:
        print(f"\n{'='*40}")
        print(f"Running Active Learning with: {model_name.upper()}")
        print(f"{'='*40}")
        
        # Initialize active learner
        learner = ActiveLearner(df, results_path=RESULTS_PATH)
        
        # Run active learning loop
        results = learner.run_active_learning_loop(
            initial_sample_size=5000,
            samples_per_iteration=2000,
            n_iterations=10,
            test_size=0.2,
            model_name=model_name,
            save_confusion_matrices=True
        )
        
        all_results.append(results)
        
        # Get uncertainty data for visualization
        uncertainty_data = learner.get_uncertainty_visualization_data()
        uncertainty_path = f"{RESULTS_PATH}/part2_uncertainty_data_{model_name}.csv"
        uncertainty_data.to_csv(uncertainty_path, index=False)
        print(f"Uncertainty data saved to {uncertainty_path}")
    
    # Combine all model results
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # Save results
    results_path = f"{RESULTS_PATH}/part2_active_learning.csv"
    combined_results.to_csv(results_path, index=False)
    print(f"\nActive learning results saved to {results_path}")
    
    # Also save as JSON
    json_path = f"{RESULTS_PATH}/part2_active_learning.json"
    combined_results.to_json(json_path, orient='records', indent=2, default_handler=str)
    print(f"JSON results saved to {json_path}")
    
    # Save legacy uncertainty data (first model only for backward compatibility)
    if os.path.exists(f"{RESULTS_PATH}/part2_uncertainty_data_{models_to_run[0]}.csv"):
        import shutil
        shutil.copy(
            f"{RESULTS_PATH}/part2_uncertainty_data_{models_to_run[0]}.csv",
            f"{RESULTS_PATH}/part2_uncertainty_data.csv"
        )
    
    print("\n" + "="*60)
    print("PART 2 RESULTS SUMMARY")
    print("="*60)
    
    # Show comparison for each model
    for model_name in models_to_run:
        model_results = combined_results[combined_results['model_name'] == model_name]
        
        al_results = model_results[model_results['sampling_method'].isin(['uncertainty', 'initial_stratified'])]
        random_results = model_results[model_results['sampling_method'] == 'random_baseline']
        
        print(f"\n{model_name.upper()}:")
        print("  Active Learning (Uncertainty Sampling):")
        if len(al_results) > 0:
            final_al = al_results.iloc[-1]
            print(f"    Final F1: {final_al['f1_score']:.4f}, ROC-AUC: {final_al['roc_auc']:.4f}")
        
        print("  Random Sampling Baseline:")
        if len(random_results) > 0:
            final_rand = random_results.iloc[-1]
            print(f"    Final F1: {final_rand['f1_score']:.4f}, ROC-AUC: {final_rand['roc_auc']:.4f}")
    
    return combined_results


if __name__ == "__main__":
    os.makedirs(RESULTS_PATH, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_PATH, 'feature_importance'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_PATH, 'confusion_matrices'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_PATH, 'confusion_matrices', 'active_learning'), exist_ok=True)
    
    print("\n" + "#"*60)
    print("#" + " "*20 + "ML EXPERIMENTS" + " "*24 + "#")
    print("#"*60 + "\n")
    
    print("Models to train:", ALL_MODELS)
    print()
    
    # Run Part 1 with all models
    part1_results = run_part1_experiments(train_all_models=True)
    
    # Run Part 2 with multiple models (XGBoost, LightGBM, Random Forest)
    # Note: Using subset for reasonable runtime
    part2_models = ['xgboost', 'lightgbm', 'random_forest']
    part2_results = run_part2_experiments(models_to_run=part2_models)
    
    print("\n" + "="*60)
    print("ALL EXPERIMENTS COMPLETE")
    print(f"Results saved to {RESULTS_PATH}/")
    print("="*60)
    
    print("\nFiles generated:")
    for root, dirs, files in os.walk(RESULTS_PATH):
        for f in files:
            filepath = os.path.join(root, f)
            relpath = os.path.relpath(filepath, RESULTS_PATH)
            size = os.path.getsize(filepath) / 1024  # KB
            print(f"  - {relpath} ({size:.1f} KB)")
