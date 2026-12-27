# Hotel Reservation Cancellation Prediction - MLOps Project

An end-to-end MLOps project that predicts whether a hotel customer will cancel a reservation. The project downloads data from Google Cloud Storage, processes and balances the data, trains a LightGBM classifier, logs experiments with MLflow, serves predictions through Flask, and deploys the container to Google Cloud Run through Jenkins CI/CD.

## System Overview

```mermaid
flowchart LR
    A[Raw dataset in GCS] --> B[Data ingestion]
    B --> C[Train / test split]
    C --> D[Data preprocessing]
    D --> E[SMOTE balancing]
    E --> F[Random Forest feature selection]
    F --> G[LightGBM training]
    G --> H[Model evaluation]
    H --> I[(lgbm_model.pkl)]
    I --> J[Flask web application]
    J --> K[Google Cloud Run]
```

## Training Pipeline

```mermaid
flowchart TD
    A[Start training pipeline] --> B[Read config/config.yaml]
    B --> C[Download CSV from GCS]
    C --> D[Split 80 percent train / 20 percent test]
    D --> E[Remove unwanted columns and duplicates]
    E --> F[Label encode categorical columns]
    F --> G[Reduce highly skewed numerical features]
    G --> H[Balance each split with SMOTE]
    H --> I[Select 10 features with Random Forest]
    I --> J[RandomizedSearchCV for LightGBM]
    J --> K[Evaluate accuracy, precision, recall and F1]
    K --> L[Save artifacts/models/lgbm_model.pkl]
    L --> M[Log datasets, parameters and metrics to MLflow]
```

## Prediction Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Flask app
    participant M as LightGBM model

    U->>F: Submit reservation details
    F->>F: Convert form values into feature array
    F->>M: model.predict(features)
    M-->>F: Cancellation prediction
    F-->>U: Show cancellation result
```

## CI/CD Deployment Flow

```mermaid
flowchart LR
    A[Developer pushes code] --> B[Jenkins pipeline]
    B --> C[Clone main branch]
    C --> D[Create Python virtual environment]
    D --> E[pip install -e .]
    E --> F[Build Docker image]
    F --> G[Push image to GCR]
    G --> H[Authenticate with GCP service account]
    H --> I[Deploy image to Cloud Run]
    I --> J[Public prediction URL]
```

## Project Structure

```text
mlops_gcp/
|-- PROJECT CODE/
|   |-- application.py              # Flask web server and prediction endpoint
|   |-- Dockerfile                  # Application container definition
|   |-- Jenkinsfile                 # Jenkins build and Cloud Run deployment pipeline
|   |-- requirements.txt            # Python dependencies
|   |-- setup.py                    # Editable package configuration
|   |-- pipeline/
|   |   `-- training_pipeline.py    # Training pipeline entry point
|   |-- config/
|   |   |-- config.yaml             # GCS and preprocessing settings
|   |   |-- paths_config.py         # Project artifact paths
|   |   `-- model_params.py         # LightGBM and search parameters
|   |-- src/
|   |   |-- data_ingestion.py       # GCS download and train/test split
|   |   |-- data_preprocessing.py   # Cleaning, balancing and feature selection
|   |   |-- model_training.py       # Training, evaluation and MLflow logging
|   |   `-- logger.py               # Logging configuration
|   |-- utils/
|   |   `-- common_functions.py     # YAML and data-loading helpers
|   |-- templates/index.html        # Prediction form
|   |-- static/style.css            # Web interface styling
|   |-- artifacts/                  # Raw, processed and trained model artifacts
|   `-- custom_jenkins/
|       `-- Dockerfile              # Jenkins image with Docker and gcloud CLI
|-- CI-CD Deployment Materials/
|   |-- STEPS.md
|   `-- STEPS FOR CI-CD Deployment on Jenkins.txt
`-- DATASET/
    `-- Hotel Reservations.csv/
```

## Dataset and Features

The training pipeline downloads `Hotel_Reservations.csv` from this GCS configuration:

- Bucket: `my_bucket_9897`
- Object: `Hotel_Reservations.csv`
- Training split: 80%
- Test split: 20%

The prediction form uses these model inputs:

| Feature | Description |
|---|---|
| `lead_time` | Days between booking and arrival |
| `no_of_special_request` | Number of special requests |
| `avg_price_per_room` | Average room price |
| `arrival_month` | Arrival month from 1 to 12 |
| `arrival_date` | Arrival day from 1 to 31 |
| `market_segment_type` | Encoded customer segment |
| `no_of_week_nights` | Number of weekday nights |
| `no_of_weekend_nights` | Number of weekend nights |
| `type_of_meal_plan` | Encoded meal plan |
| `room_type_reserved` | Encoded room type |

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- LightGBM
- imbalanced-learn / SMOTE
- MLflow
- Flask
- Docker
- Jenkins
- Google Cloud Storage
- Google Container Registry
- Google Cloud Run

## Prerequisites

- Python 3.10 or later
- Docker Desktop
- Google Cloud project and billing enabled
- GCP service account with permissions for:
  - Cloud Storage access
  - Container Registry or Artifact Registry push
  - Cloud Run deployment
- Jenkins with Docker access and the gcloud CLI
- Jenkins credentials:
  - `github-token` - GitHub SCM credential
  - `gcp-key` - service-account JSON file credential

## Local Setup

Run all project commands from the `PROJECT CODE` directory.

```powershell
cd "PROJECT CODE"
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Authenticate with Google Cloud and set the project:

```powershell
gcloud auth application-default login
gcloud config set project <YOUR_GCP_PROJECT_ID>
```

Run the training pipeline:

```powershell
python pipeline/training_pipeline.py
```

Start the Flask application:

```powershell
python application.py
```

Open `http://localhost:8080`. The application currently listens on port `8080`.

## Docker Build and Run

The Docker image trains the model before starting Flask:

```powershell
cd "PROJECT CODE"
docker build -t hotel-reservation-app .
docker run --rm -p 8080:8080 hotel-reservation-app
```

Then open `http://localhost:8080`.

> The Dockerfile exposes port `5000`, but `application.py` currently binds Flask to port `8080`. Keep the runtime mapping consistent or update the application and Dockerfile to use the same port.

For Cloud Run, the container should listen on the port assigned by the platform (normally through the `PORT` environment variable). Update `application.py` before deploying if stricter Cloud Run port configuration is needed.

## Jenkins Setup

The included custom Jenkins image adds Python, Docker CLI, and Google Cloud CLI.

```powershell
cd "PROJECT CODE\custom_jenkins"
docker build -t jenkins-dind .

docker run -d --name jenkins-dind `
  --privileged `
  -p 8080:8080 -p 50000:50000 `
  -v //var/run/docker.sock:/var/run/docker.sock `
  -v jenkins_home:/var/jenkins_home `
  jenkins-dind
```

Open `http://localhost:8080`, complete the Jenkins setup, and configure:

1. A pipeline job connected to the GitHub repository.
2. A file credential named `gcp-key` containing the service-account JSON.
3. A Git credential named `github-token`.
4. Jenkins access to the Docker socket.

The pipeline in `Jenkinsfile` performs these stages:

1. Clone the repository's `main` branch.
2. Create a virtual environment and install dependencies.
3. Authenticate to GCP.
4. Build and push `gcr.io/<project>/ml-project:latest`.
5. Deploy it to Google Cloud Run in `us-central1`.

Before running the pipeline, replace the repository URL and GCP project ID in `Jenkinsfile` if they differ from your environment.

## MLflow Experiment Tracking

The model-training stage starts an MLflow run and logs:

- Training dataset artifact
- Test dataset artifact
- Trained model artifact
- Best hyperparameters
- Accuracy
- Precision
- Recall
- F1 score

To launch a local MLflow UI:

```powershell
cd "PROJECT CODE"
mlflow ui
```

Open `http://localhost:5000`.

## Configuration

Main settings are stored in `PROJECT CODE/config/config.yaml`:

- GCS bucket and source filename
- Train/test ratio
- Categorical and numerical columns
- Skewness threshold
- Number of selected features

Model and hyperparameter search settings are stored in `PROJECT CODE/config/model_params.py`.

## Troubleshooting

### GCS download fails

- Run `gcloud auth application-default login`.
- Confirm the service account can read the configured bucket.
- Verify `bucket_name` and `bucket_file_name` in `config/config.yaml`.

### Jenkins cannot run Docker

- Confirm Docker Desktop is running.
- Confirm `/var/run/docker.sock` is mounted.
- Confirm the Jenkins user belongs to the Docker group.
- Restart the Jenkins container after changing permissions.

### Jenkins cannot find gcloud

- Verify the custom Jenkins image was rebuilt after its Dockerfile changed.
- Confirm the gcloud binary exists under `/var/jenkins_home/google-cloud-sdk/bin`.

### Flask loads the model and fails

- Run `python pipeline/training_pipeline.py` first.
- Confirm `artifacts/models/lgbm_model.pkl` exists.
- Run the process from the `PROJECT CODE` directory so relative paths resolve correctly.
