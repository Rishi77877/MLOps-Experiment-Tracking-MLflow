# Assignment 2 — Track ML experiments using MLflow

Three classifiers (Decision Tree, Random Forest and Logistic Regression) are trained on the same stratified 80/20 split of Iris. The CSV is derived from scikit-learn's Iris dataset; one numerical value is intentionally masked to demonstrate preprocessing. A median imputer and StandardScaler are fitted on training data only. LabelEncoder encodes the target species. Each named MLflow run logs hyperparameters, accuracy, macro precision/recall/F1, a confusion matrix PNG, classification report, dataset and trained pipeline.

## Run (PowerShell, from this directory)

```powershell
python -m pip install -r requirements.txt
git init
git add .
git commit -m "Add MLflow experiment tracking project"
python src/train.py
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 and select **Iris Classification Experiment**. Compare all three runs. Open any run's artifacts and then the **Models** / Model Registry page to verify `IrisBestModel` and its version.

Best model is selected by highest macro F1, then accuracy, then alphabetical model name if tied. It is registered with alias `champion` and exported with the target encoder to `models/best_model.joblib`. The comparison CSV, per-model artifacts and local MLflow database are generated on execution. Results depend on installed library versions. The SQLite backend needs no cloud service. Stop the local server with Ctrl+C.

## Evidence

Save actual screenshots of terminal model comparison/registration, three experiment runs in the UI (with metrics), logged params and artifacts, and registered model. Generated tracking data is kept local; Git tracks code, dataset and documentation. For submission include generated models and tracking files separately if required, and upload source to the public GitHub repository without credentials.
