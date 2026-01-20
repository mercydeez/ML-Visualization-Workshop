"""
FastAPI Backend for ML Visualization Dashboard
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import json
import os
import math
from typing import Optional, Any, List, Dict, Union


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively sanitize an object for JSON serialization.
    Handles: NaN, Infinity, -Infinity, numpy types, pandas Timestamps.
    
    Returns a JSON-safe version of the object.
    """
    if obj is None:
        return None
    
    # Handle numpy scalar types
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(item) for item in obj.tolist()]
    
    # Handle pandas Timestamp
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat() if pd.notna(obj) else None
    
    # Handle standard Python float
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    
    # Handle dict
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    
    # Handle list/tuple
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(item) for item in obj]
    
    # Return as-is for other types (str, int, bool, etc.)
    return obj


def sanitize_dataframe(df: pd.DataFrame, debug_label: str = "") -> List[Dict]:
    """
    Convert a DataFrame to a list of dicts with full JSON sanitization.
    
    Args:
        df: pandas DataFrame to convert
        debug_label: label for debug output (endpoint name)
    
    Returns:
        List of sanitized dictionaries ready for JSON serialization
    """
    # Count problematic values before sanitization
    nan_count = df.isna().sum().sum()
    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
    
    if debug_label:
        print(f"[{debug_label}] Sanitizing {len(df)} rows: {nan_count} NaN, {inf_count} Inf values found")
    
    # Replace inf/-inf with NaN first
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Convert to records
    records = df.to_dict(orient="records")
    
    # Deep sanitize each record
    sanitized = [sanitize_for_json(record) for record in records]
    
    return sanitized


app = FastAPI(
    title="ML Visualization API",
    description="Backend API for ML sampling strategies and active learning visualization",
    version="1.0.0"
)

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
RESULTS_PATH = "/app/results"
DATA_PATH = "/app/data"


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "ML Visualization API",
        "version": "1.0.0"
    }


@app.get("/api/status")
async def get_status():
    """
    Get experiment status - checks if results are available
    """
    part1_ready = os.path.exists(f"{RESULTS_PATH}/part1_summary.csv")
    part2_ready = os.path.exists(f"{RESULTS_PATH}/part2_active_learning.csv")
    data_ready = os.path.exists(f"{DATA_PATH}/transactions.parquet")
    
    return {
        "data_generated": data_ready,
        "part1_complete": part1_ready,
        "part2_complete": part2_ready,
        "all_ready": part1_ready and part2_ready,
        "message": "All experiments complete" if (part1_ready and part2_ready) 
                   else "Experiments still running - please wait ~10-15 minutes"
    }


@app.get("/api/part1/summary")
async def get_part1_summary():
    """
    Get Part 1 sampling comparison summary
    
    Returns a list of results comparing random, stratified, and cluster-based
    sampling strategies across different sample sizes.
    """
    try:
        filepath = f"{RESULTS_PATH}/part1_summary.csv"
        df = pd.read_csv(filepath)
        records = sanitize_dataframe(df, debug_label="part1_summary")
        return JSONResponse(content=jsonable_encoder(records))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail="Part 1 results not found. Run experiments first using docker-compose up."
        )


@app.get("/api/part1/detailed/{sample_size}")
async def get_part1_detailed(sample_size: int):
    """
    Get detailed Part 1 results for specific sample size
    
    Args:
        sample_size: One of 10000, 50000, or 100000
        
    Returns detailed metrics including confusion matrix for each strategy.
    """
    valid_sizes = [10000, 50000, 100000]
    if sample_size not in valid_sizes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sample size. Must be one of: {valid_sizes}"
        )
    
    try:
        filepath = f"{RESULTS_PATH}/part1_detailed_{sample_size}.json"
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail=f"Results for sample size {sample_size} not found."
        )


@app.get("/api/part2/results")
async def get_part2_results():
    """
    Get Part 2 active learning results
    
    Returns iteration-by-iteration results comparing uncertainty sampling
    (active learning) with random sampling baseline.
    """
    try:
        filepath = f"{RESULTS_PATH}/part2_active_learning.csv"
        df = pd.read_csv(filepath)
        records = sanitize_dataframe(df, debug_label="part2_results")
        return JSONResponse(content=jsonable_encoder(records))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail="Part 2 results not found. Run experiments first."
        )


@app.get("/api/part2/uncertainty")
async def get_uncertainty_data(
    iteration: Optional[int] = Query(None, description="Filter by specific iteration")
):
    """
    Get uncertainty visualization data
    
    Args:
        iteration: Optional filter for specific iteration number
        
    Returns sampled points with entropy (uncertainty) values for visualization.
    """
    try:
        filepath = f"{RESULTS_PATH}/part2_uncertainty_data.csv"
        df = pd.read_csv(filepath)
        
        if iteration is not None:
            df = df[df['iteration'] == iteration]
        
        # Sample if too large for efficient transfer
        if len(df) > 5000:
            df = df.sample(n=5000, random_state=42)
        
        records = sanitize_dataframe(df, debug_label="part2_uncertainty")
        return JSONResponse(content=jsonable_encoder(records))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail="Uncertainty data not found."
        )


@app.get("/api/data/stats")
async def get_data_stats():
    """
    Get dataset statistics
    
    Returns summary statistics about the generated transaction dataset
    including class distribution, amount statistics, and date range.
    """
    try:
        filepath = f"{DATA_PATH}/transactions.parquet"
        df = pd.read_parquet(filepath)
        
        class_dist = df['is_laundered'].value_counts().to_dict()
        
        stats = {
            "total_records": int(len(df)),
            "features": int(len(df.columns)),
            "class_distribution": {
                "normal": int(class_dist.get(0, 0)),
                "laundered": int(class_dist.get(1, 0))
            },
            "fraud_rate": round(df['is_laundered'].mean() * 100, 2),
            "imbalance_ratio": f"1:{int(class_dist.get(0, 1) / max(class_dist.get(1, 1), 1))}",
            "amount_stats": {
                "mean": round(float(df['amount'].mean()), 2),
                "median": round(float(df['amount'].median()), 2),
                "max": round(float(df['amount'].max()), 2),
                "min": round(float(df['amount'].min()), 2),
                "std": round(float(df['amount'].std()), 2)
            },
            "date_range": {
                "start": str(df['timestamp'].min()),
                "end": str(df['timestamp'].max())
            }
        }
        
        return stats
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail="Dataset not found. Generate data first."
        )


@app.get("/api/data/sample")
async def get_data_sample(
    n: int = Query(100, description="Number of samples to return", ge=1, le=1000)
):
    """
    Get sample of transactions
    
    Args:
        n: Number of samples (1-1000, default 100)
        
    Returns a random sample of transactions for inspection.
    """
    try:
        filepath = f"{DATA_PATH}/transactions.parquet"
        df = pd.read_parquet(filepath)
        sample = df.sample(n=min(n, len(df)), random_state=42)
        
        # Convert timestamp to string for JSON
        sample['timestamp'] = sample['timestamp'].astype(str)
        
        records = sanitize_dataframe(sample, debug_label="data_sample")
        return JSONResponse(content=jsonable_encoder(records))
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, 
            detail="Dataset not found."
        )


@app.get("/api/health")
async def health_check():
    """
    Comprehensive health check
    
    Checks availability of data and results files.
    """
    health = {
        "api": "healthy",
        "data_available": os.path.exists(f"{DATA_PATH}/transactions.parquet"),
        "part1_results": os.path.exists(f"{RESULTS_PATH}/part1_summary.csv"),
        "part2_results": os.path.exists(f"{RESULTS_PATH}/part2_active_learning.csv"),
        "uncertainty_data": os.path.exists(f"{RESULTS_PATH}/part2_uncertainty_data.csv"),
        "feature_importance": os.path.exists(f"{RESULTS_PATH}/feature_importance"),
        "confusion_matrices": os.path.exists(f"{RESULTS_PATH}/confusion_matrices")
    }
    
    health["ready"] = all([
        health["data_available"],
        health["part1_results"],
        health["part2_results"]
    ])
    
    return health


@app.get("/api/feature-importance")
async def get_feature_importance(
    model: Optional[str] = Query(None, description="Filter by model name"),
    strategy: Optional[str] = Query(None, description="Filter by sampling strategy"),
    sample_size: Optional[int] = Query(None, description="Filter by sample size")
):
    """
    Get feature importance data from Part 1 experiments.
    
    Returns feature importance scores for each model/strategy combination.
    """
    try:
        # Read from the summary JSON files that contain feature importance
        all_importance = []
        
        sample_sizes = [10000, 50000, 100000]
        for size in sample_sizes:
            if sample_size is not None and size != sample_size:
                continue
                
            filepath = f"{RESULTS_PATH}/part1_detailed_{size}.json"
            if os.path.exists(filepath):
                with open(filepath, 'r') as f:
                    data = json.load(f)
                
                for strat_name, strat_data in data.items():
                    if strategy is not None and strat_name != strategy:
                        continue
                    
                    for model_name, metrics in strat_data.items():
                        if model is not None and model_name != model:
                            continue
                        
                        if 'feature_importance' in metrics and metrics['feature_importance']:
                            importance_entry = {
                                'model_name': model_name,
                                'strategy': strat_name,
                                'sample_size': size,
                                'feature_importance': metrics['feature_importance'],
                                'f1_score': metrics.get('f1_score'),
                                'roc_auc': metrics.get('roc_auc')
                            }
                            all_importance.append(importance_entry)
        
        if not all_importance:
            raise HTTPException(
                status_code=404,
                detail="No feature importance data found. Run experiments first."
            )
        
        return sanitize_for_json(all_importance)
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Feature importance data not found. Run experiments first."
        )


@app.get("/api/feature-importance/plots")
async def list_feature_importance_plots():
    """
    List available feature importance plot files.
    
    Returns list of PNG filenames in the feature_importance directory.
    """
    fi_dir = f"{RESULTS_PATH}/feature_importance"
    
    if not os.path.exists(fi_dir):
        raise HTTPException(
            status_code=404,
            detail="Feature importance directory not found."
        )
    
    plots = []
    for f in os.listdir(fi_dir):
        if f.endswith('.png'):
            # Parse filename: feature_importance_{model}_{strategy}_{sample_size}.png
            parts = f.replace('.png', '').split('_')
            if len(parts) >= 5:
                plots.append({
                    'filename': f,
                    'model': parts[2],
                    'strategy': parts[3],
                    'sample_size': int(parts[4]) if parts[4].isdigit() else parts[4],
                    'path': f"/results/feature_importance/{f}"
                })
    
    return plots


@app.get("/api/confusion-matrices")
async def get_confusion_matrices(
    model: Optional[str] = Query(None, description="Filter by model name"),
    strategy: Optional[str] = Query(None, description="Filter by sampling strategy")
):
    """
    Get confusion matrix summary data.
    
    Returns TP, TN, FP, FN and metrics for each model/strategy/iteration.
    """
    try:
        # Try to read from the confusion matrix summary CSV
        csv_path = f"{RESULTS_PATH}/confusion_matrices/confusion_matrix_summary.csv"
        json_path = f"{RESULTS_PATH}/confusion_matrices/confusion_matrix_summary.json"
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            
            if model is not None:
                df = df[df['model_name'] == model]
            if strategy is not None:
                df = df[df['sampling_method'] == strategy]
            
            records = sanitize_dataframe(df, debug_label="confusion_matrices")
            return JSONResponse(content=jsonable_encoder(records))
        
        elif os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            if model is not None:
                data = [d for d in data if d.get('model_name') == model]
            if strategy is not None:
                data = [d for d in data if d.get('sampling_method') == strategy]
            
            return sanitize_for_json(data)
        
        else:
            raise HTTPException(
                status_code=404,
                detail="Confusion matrix summary not found. Run experiments first."
            )
    
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Confusion matrix data not found."
        )


@app.get("/api/confusion-matrices/plots")
async def list_confusion_matrix_plots(
    experiment: Optional[str] = Query(None, description="Filter by experiment: 'part1' or 'active_learning'")
):
    """
    List available confusion matrix plot files.
    
    Returns list of PNG filenames with metadata.
    """
    cm_dir = f"{RESULTS_PATH}/confusion_matrices"
    
    if not os.path.exists(cm_dir):
        raise HTTPException(
            status_code=404,
            detail="Confusion matrices directory not found."
        )
    
    plots = []
    
    # List Part 1 confusion matrices
    if experiment is None or experiment == 'part1':
        for f in os.listdir(cm_dir):
            if f.endswith('.png') and not os.path.isdir(os.path.join(cm_dir, f)):
                plots.append({
                    'filename': f,
                    'experiment': 'part1',
                    'path': f"/results/confusion_matrices/{f}"
                })
    
    # List Active Learning confusion matrices
    al_dir = os.path.join(cm_dir, 'active_learning')
    if (experiment is None or experiment == 'active_learning') and os.path.exists(al_dir):
        for f in os.listdir(al_dir):
            if f.endswith('.png'):
                # Parse: confusion_matrix_{model}_{strategy}_iter{N}.png
                parts = f.replace('.png', '').split('_')
                iter_num = None
                for p in parts:
                    if p.startswith('iter'):
                        iter_num = int(p.replace('iter', ''))
                
                plots.append({
                    'filename': f,
                    'experiment': 'active_learning',
                    'model': parts[2] if len(parts) > 2 else None,
                    'strategy': parts[3] if len(parts) > 3 else None,
                    'iteration': iter_num,
                    'path': f"/results/confusion_matrices/active_learning/{f}"
                })
    
    return plots


@app.get("/api/part2/confusion-matrices-summary")
async def get_part2_confusion_matrices_summary(
    model: Optional[str] = Query(None, description="Filter by model name (xgboost, lightgbm, random_forest)")
):
    """
    Get confusion matrix summary for Part 2 active learning experiments.
    
    Shows TP, TN, FP, FN evolution across iterations for each model.
    """
    try:
        csv_path = f"{RESULTS_PATH}/confusion_matrices/confusion_matrix_summary.csv"
        
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            
            if model is not None:
                df = df[df['model_name'] == model]
            
            # Group by model and iteration
            summary = df.groupby(['model_name', 'iteration', 'sampling_method']).agg({
                'tp': 'first',
                'tn': 'first',
                'fp': 'first',
                'fn': 'first',
                'precision': 'first',
                'recall': 'first',
                'f1_score': 'first',
                'roc_auc': 'first',
                'training_samples': 'first'
            }).reset_index()
            
            records = sanitize_dataframe(summary, debug_label="part2_cm_summary")
            return JSONResponse(content=jsonable_encoder(records))
        
        else:
            raise HTTPException(
                status_code=404,
                detail="Part 2 confusion matrix summary not found."
            )
    
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Confusion matrix data not found."
        )


@app.get("/api/models")
async def list_models():
    """
    List available ML models used in experiments.
    
    Returns model names and their types.
    """
    models = [
        {
            "name": "logistic_regression",
            "display_name": "Logistic Regression",
            "type": "linear",
            "has_feature_importance": True
        },
        {
            "name": "random_forest",
            "display_name": "Random Forest",
            "type": "ensemble",
            "has_feature_importance": True
        },
        {
            "name": "xgboost",
            "display_name": "XGBoost",
            "type": "boosting",
            "has_feature_importance": True
        },
        {
            "name": "gradient_boosting",
            "display_name": "Gradient Boosting",
            "type": "boosting",
            "has_feature_importance": True
        },
        {
            "name": "lightgbm",
            "display_name": "LightGBM",
            "type": "boosting",
            "has_feature_importance": True
        },
        {
            "name": "svm",
            "display_name": "SVM (RBF Kernel)",
            "type": "kernel",
            "has_feature_importance": False
        },
        {
            "name": "knn",
            "display_name": "K-Nearest Neighbors",
            "type": "instance-based",
            "has_feature_importance": False
        }
    ]
    return models
