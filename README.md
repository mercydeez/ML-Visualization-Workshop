# ML Visualization Workshop

## Large-Scale Data Visualization for AI Engineers
### Predicting Money Laundered Transactions — Sampling, Aggregation & Model Monitoring

---

## 🎯 Overview

This workshop demonstrates how sampling and aggregation strategies affect machine learning model performance when working with large-scale imbalanced datasets. The project includes:

1. **Synthetic Data Generator** — Creates 1M+ money laundering transaction records
2. **ML Experimentation Pipeline** — Compares sampling strategies and their impact on model performance
3. **Active Learning Module** — Uncertainty-based intelligent sampling
4. **Real-time Monitoring Dashboard** — Next.js + Tailwind CSS dashboard to visualize results

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Data Generator │───▶│   ML Pipeline   │───▶│   FastAPI API   │───▶│   Dashboard     │
│                 │    │                 │    │                 │    │                 │
│  • 1M records   │    │  • Sampling     │    │  • REST API     │    │  • React/Next   │
│  • 1.5% fraud   │    │  • XGBoost      │    │  • JSON results │    │  • Recharts     │
│  • Parquet      │    │  • Active Learn │    │  • Swagger docs │    │  • Tailwind     │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘
         │                      │                      │                      │
         └──────────────────────┴──────────────────────┴──────────────────────┘
                                    Docker Compose
```

## 🚀 Quick Start

### Prerequisites

- Docker Desktop installed and running
- 4GB+ available RAM
- 10GB+ free disk space

### One-Command Setup

```bash
# Clone the repository (if applicable)
cd ml-visualization-workshop

# Build and run everything
docker-compose up --build
```

This will:
1. Generate 1M synthetic transactions (~2 minutes)
2. Run ML experiments (~10-15 minutes)
3. Start the API server
4. Start the dashboard

### Access Points

| Service | URL | Description |
|---------|-----|-------------|
| 📊 Dashboard | http://localhost:3000 | Main visualization interface |
| 📚 API Docs | http://localhost:8000/docs | FastAPI Swagger documentation |
| ❤️ API Health | http://localhost:8000/api/health | Health check endpoint |

## 📁 Project Structure

```
ml-visualization-workshop/
├── docker-compose.yml          # Orchestrates all services
├── README.md                   # This file
│
├── data-generator/             # Synthetic data creation
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── generate_data.py        # Main data generation script
│   └── data/                   # Output directory (generated)
│
├── ml-pipeline/                # ML experimentation
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── src/
│   │   ├── sampling_strategies.py   # Random, stratified, cluster-based
│   │   ├── model_training.py        # XGBoost training & evaluation
│   │   ├── active_learning.py       # Uncertainty sampling
│   │   └── utils.py                 # Helper functions
│   ├── experiments/
│   │   └── run_experiments.py       # Main experiment runner
│   └── results/                     # Output directory (generated)
│
├── api/                        # FastAPI backend
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py                 # API endpoints
│
└── dashboard/                  # Next.js frontend
    ├── Dockerfile
    ├── package.json
    ├── tailwind.config.js
    ├── app/
    │   ├── layout.tsx
    │   ├── page.tsx
    │   ├── globals.css
    │   └── components/         # Visualization components
    │       ├── SamplingComparison.tsx
    │       ├── ActiveLearningProgress.tsx
    │       ├── UncertaintyHeatmap.tsx
    │       ├── ConfidenceDistribution.tsx
    │       └── ModelPerformanceChart.tsx
    └── lib/
        └── api.ts              # API client
```

## 🧪 Workshop Parts

### Part 1: Sampling Strategy Comparison

Compare how different sampling strategies affect model performance on imbalanced data:

- **Random Sampling**: Naïve approach — often misses minority class
- **Stratified Sampling**: Preserves class distribution — maintains 1.5% fraud ratio
- **Cluster-based Sampling**: Uses K-Means to ensure feature space coverage

**Key Insight**: Stratified sampling typically outperforms random sampling on imbalanced datasets because it ensures the model sees enough examples of both classes.

### Part 2: Active Learning with Uncertainty Sampling

Implement intelligent sample selection based on model uncertainty:

1. Train baseline model on small sample
2. Identify points where model is most uncertain (high entropy)
3. Add uncertain points to training set
4. Measure performance improvement vs random sampling

**Key Insight**: Active learning can achieve the same performance as random sampling with 30-40% fewer labeled samples — critical for expensive labeling scenarios.

## 📊 Generated Data Schema

| Feature | Type | Description |
|---------|------|-------------|
| `transaction_id` | string | Unique identifier |
| `timestamp` | datetime | Transaction time (1 year span) |
| `amount` | float | Transaction amount (USD) |
| `sender_account_age_days` | int | Age of sender's account |
| `receiver_account_age_days` | int | Age of receiver's account |
| `sender_transaction_count_30d` | int | Sender's 30-day transaction count |
| `is_international` | bool | Cross-border transaction |
| `is_high_risk_country` | bool | Receiver in high-risk jurisdiction |
| `amount_deviation_from_avg` | float | Deviation from sender's average |
| `is_round_amount` | bool | Round number amount (e.g., 1000) |
| `is_laundered` | int | **TARGET** — 1 if fraud, 0 otherwise |

**Class Distribution**: 1.5% fraud (15,000) / 98.5% normal (985,000)

## 🛠️ Development Commands

```bash
# Run in detached mode
docker-compose up -d

# View logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f api

# Stop all services
docker-compose down

# Reset everything (including data)
docker-compose down -v

# Rebuild specific service
docker-compose up --build api
```

## 🔧 Troubleshooting

### Common Issues

**"Data Not Available" in Dashboard**
- Ensure experiments have completed: `docker-compose logs ml-pipeline`
- Check API health: http://localhost:8000/api/health

**Port Already in Use**
```bash
# Change ports in docker-compose.yml or stop conflicting services
docker-compose down
# Then restart
docker-compose up
```

**Memory Issues**
- Ensure Docker has at least 4GB RAM allocated
- Close other memory-intensive applications

**Build Failures**
```bash
# Clean rebuild
docker-compose down -v
docker system prune -f
docker-compose up --build
```

## 📈 Expected Results

### Part 1: Sampling Comparison (at 100K samples)
- Random Sampling: F1 ~0.50-0.60 (poor recall)
- Stratified Sampling: F1 ~0.70-0.75 (best balanced)
- Cluster-based Sampling: F1 ~0.65-0.72

### Part 2: Active Learning
- Achieves target F1 with ~40% fewer samples than random
- Entropy decreases over iterations as model becomes more confident

## 🎓 Learning Objectives

By completing this workshop, you will:

- ✅ Understand how sampling strategies affect ML on imbalanced data
- ✅ Implement uncertainty sampling for active learning
- ✅ Visualize model confidence and decision boundaries
- ✅ Build production-style monitoring dashboards
- ✅ Use Docker to containerize ML pipelines

## 📚 Further Reading

- [Active Learning Literature Survey](https://burrsettles.com/pub/settles.activelearning.pdf)
- [Imbalanced Learning](https://imbalanced-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)

---

**Workshop created for MAIB Students — SP Jain School of Global Management**
