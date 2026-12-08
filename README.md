# Wimbledon Aces – MLOps Pipeline

Predicts how many **aces** a player serves in a Wimbledon match, and automates the model's whole lifecycle with GitHub Actions, Docker, Kubernetes (Kind) and Argo CD.

Final MLOps assessment – Big Data Architecture, ATU (December 2026).

![Pipeline architecture](architecture.png)


## The model

- Multiple linear regression from my Data Science CA3, rewritten from R into Python (`WimbeldonMLOps.py`).
- **Inputs:** `height` (cm), `service_points` (service points played) and `result` (`Won` or `Lost`).
- **Output:** predicted aces for that player in that match.
- **Data:** Jeff Sackmann's ATP match files, Wimbledon only, one row per player per match.
- **Results:** RMSE about 5.5 aces on matches held back for testing.

```
curl "http://<node-ip>:30008/predict?height=198&service_points=113&result=Won"
{"predicted_aces": 16.1}
```

## The pipeline

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | Every pull request into `develop` or `main` | Trains the model, runs the data and API tests, checks the Docker image builds |
| `pipeline.yml` | Merge to `main`, manual, or retraining | **train-and-test** on a self-hosted runner (Google VM) → **build-and-push** the image to Docker Hub → **deploy** by committing the new image tag to `k8s/deployment.yaml` |
| `retrain.yml` | New data on `main`, the 1st of each month, or manual | `drift_check.py` compares the newest season with earlier ones; a change above 5% starts the pipeline to retrain |

**Argo CD** watches the `k8s/` folder on `main` and deploys it to a Kind cluster on the VM: a Deployment with 2 Pods and a NodePort Service on port 30008.

The trained model is **baked into the image**, so one image tag is one model version.

## Branching

`feature/*` → `develop` → `main` through pull requests checked by CI; `data/*` → `main` for new seasons of data.

## Repository layout

```
WimbeldonMLOps.py   clean the data, train, test, save model.pkl
app.py              Flask API
test_app.py         data and API tests (pytest)
drift_check.py      data drift check
Dockerfile          container image
k8s/                Kubernetes Deployment and Service
argoCD/             Argo CD Application
.github/workflows/  ci.yml, pipeline.yml, retrain.yml
data/               season files used for training
new_data/           next season, added later to show drift and retraining
```


