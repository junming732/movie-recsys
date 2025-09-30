# 🎬 Movie Recommender System

[![CI](https://github.com/YOUR_USERNAME/movie-recsys/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/movie-recsys/actions)

End-to-end movie recommendation pipeline:
- Matrix Factorization baseline (Surprise)
- FastAPI API
- Streamlit UI
- MLflow (local)
- Docker Compose orchestration
- GitHub Actions CI/CD

## 🚀 Run locally
```bash
# Train model first
python src/models/baseline_mf.py

# Build & start services
docker-compose up --build

- API: http://localhost:8000/docs
- Streamlit: http://localhost:8501
