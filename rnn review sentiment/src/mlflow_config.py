import mlflow

# Experiment name
EXPERIMENT_NAME = "NLP_RNN_Sentiment_Analysis"

# Tracking location
mlflow.set_tracking_uri("file:./mlruns")

# Create or retrieve experiment
experiment = mlflow.set_experiment(EXPERIMENT_NAME)

print("MLflow experiment configured!")
print("Experiment ID:", experiment.experiment_id)