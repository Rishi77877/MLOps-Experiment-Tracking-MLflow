"""Assignment 2: track three Iris classifiers and register the best model."""
from pathlib import Path
import os
import hashlib

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = 'Iris Classification Experiment'
REGISTRY_NAME = 'IrisBestModel'


def prepare_data():
    path = ROOT / 'data' / 'iris.csv'
    if not path.exists():
        iris = load_iris(as_frame=True)
        df = iris.data.copy()
        df['species'] = iris.target.map(dict(enumerate(iris.target_names)))
        # Deliberately mask one value to demonstrate missing-value imputation.
        df.iloc[0, 0] = float('nan')
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    X = df.drop(columns='species')
    encoder = LabelEncoder()
    y = encoder.fit_transform(df['species'])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print('Dataset shape:', df.shape)
    print('Missing numerical values before imputation:', int(X.isna().sum().sum()))
    print('Label encoding:', dict(zip(encoder.classes_, range(len(encoder.classes_)))))
    print('Training samples:', len(X_train), '| Testing samples:', len(X_test))
    return path, X_train, X_test, y_train, y_test, encoder


def build_models():
    classifiers = {
        'Decision_Tree': DecisionTreeClassifier(max_depth=4, random_state=42),
        'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Logistic_Regression': LogisticRegression(max_iter=500, random_state=42),
    }
    return {name: Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', clf),
    ]) for name, clf in classifiers.items()}


def evaluate(y_test, pred):
    return {
        'accuracy': accuracy_score(y_test, pred),
        'precision': precision_score(y_test, pred, average='macro', zero_division=0),
        'recall': recall_score(y_test, pred, average='macro', zero_division=0),
        'f1_score': f1_score(y_test, pred, average='macro', zero_division=0),
    }


def main():
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    # A local SQLite backend supports both tracking and the Model Registry.
    os.chdir(ROOT)
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    mlflow.set_registry_uri('sqlite:///mlflow.db')
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / 'mlruns' / 'iris').as_uri())
    mlflow.set_experiment(EXPERIMENT)
    print('MLflow version:', mlflow.__version__)
    print('Experiment:', EXPERIMENT)
    path, X_train, X_test, y_train, y_test, encoder = prepare_data()
    data_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    classes = encoder.classes_.tolist()
    models_dir = ROOT / 'models'
    models_dir.mkdir(exist_ok=True)
    joblib.dump(encoder, models_dir / 'label_encoder.joblib')
    rows = []

    for name, pipeline in build_models().items():
        with mlflow.start_run(run_name=name) as run:
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            metrics = evaluate(y_test, pred)
            params = pipeline.named_steps['classifier'].get_params()
            mlflow.log_params({**params, 'algorithm': name, 'test_size': 0.2,
                               'split_random_state': 42, 'stratified': True,
                               'imputation': 'median', 'scaling': 'standard',
                               'label_encoding': 'LabelEncoder', 'metric_average': 'macro',
                               'dataset_sha256': data_hash})
            mlflow.log_metrics(metrics)
            mlflow.log_dict({'classes': classes}, 'label_mapping.json')
            mlflow.log_artifact(str(path), artifact_path='data')

            run_dir = models_dir / name
            run_dir.mkdir(exist_ok=True)
            report = classification_report(y_test, pred, target_names=classes, zero_division=0)
            report_path = run_dir / 'classification_report.txt'
            report_path.write_text(report, encoding='utf-8')
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt='d', cmap='Blues',
                        xticklabels=classes, yticklabels=classes, ax=ax)
            ax.set(xlabel='Predicted', ylabel='Actual', title=name.replace('_', ' '))
            fig.tight_layout()
            cm_path = run_dir / 'confusion_matrix.png'
            fig.savefig(cm_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(cm_path))
            joblib.dump(pipeline, run_dir / 'model.joblib')
            signature = infer_signature(X_train, pipeline.predict(X_train))
            # MLflow 2.x uses artifact_path; MLflow 3.x prefers name.
            key = 'name' if int(mlflow.__version__.split('.')[0]) >= 3 else 'artifact_path'
            info = mlflow.sklearn.log_model(pipeline, skops_trusted_types=['numpy.dtype', 'sklearn.tree._tree.Tree'], **{key: 'model'}, signature=signature,
                                             input_example=X_train.head(2))
            rows.append({'model': name, **metrics, 'run_id': run.info.run_id,
                         'model_uri': info.model_uri})
            print(f'{name}: ' + ' | '.join(f'{k}={v:.4f}' for k, v in metrics.items()))

    comparison = pd.DataFrame(rows).sort_values(['f1_score', 'accuracy', 'model'],
                                                ascending=[False, False, True])
    comparison.to_csv(models_dir / 'experiment_comparison.csv', index=False)
    print('\nMODEL COMPARISON (macro precision, recall and F1):')
    print(comparison[['model', 'accuracy', 'precision', 'recall', 'f1_score']].to_string(index=False))
    best = comparison.iloc[0]
    # Choose highest macro F1, then accuracy, then model name for deterministic ties.
    version = mlflow.register_model(best['model_uri'], REGISTRY_NAME)
    client = MlflowClient()
    client.set_tag(best['run_id'], 'selected_best_model', 'true')
    client.set_registered_model_alias(REGISTRY_NAME, 'champion', version.version)
    best_pipeline = joblib.load(models_dir / best['model'] / 'model.joblib')
    joblib.dump({'pipeline': best_pipeline, 'label_encoder': encoder}, models_dir / 'best_model.joblib')
    print('\nBest model:', best['model'])
    print('Selection rule: highest macro F1, then accuracy, then model name')
    print('Registered model:', REGISTRY_NAME, '| Version:', version.version)
    print('Registry alias: champion')
    print('Best model saved: models/best_model.joblib')
    print('Experiment tracking and registration completed successfully!')


if __name__ == '__main__':
    main()

