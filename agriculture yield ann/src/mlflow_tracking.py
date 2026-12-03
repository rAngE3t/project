
import mlflow

# Configure local MLflow tracking
mlflow.set_tracking_uri("file:./mlruns")

# Create or select experiment
mlflow.set_experiment(
    "Agriculture-Crop-Yield-ANN"
)

print("MLflow Tracking URI:")
print(mlflow.get_tracking_uri())

print("\nMLflow Experiment configured!")
