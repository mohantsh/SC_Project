
import numpy as np

from nn.config import Config
from nn.network import Network
from nn.gradient_check import gradient_check

# Generate sample data
np.random.seed(42)

X = np.random.randn(300, 4)
y = np.random.randint(0, 3, 300)

# Split data
X_train, X_test = X[:240], X[240:]
y_train, y_test = y[:240], y[240:]

# Configure network
config = Config(
    layer_sizes=[4, 8, 3],
    hidden_activation="relu",
    output_activation="softmax",
    learning_rate=0.01,
    epochs=100,
    batch_size=32,
    seed=42
)

# Create model
model = Network(config)

# Train
model.train(X_train, y_train, X_test, y_test)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Loss:", loss)
print("Test Accuracy:", accuracy)

# Predict
predictions = model.predict(X_test)
print("Predictions:", predictions[:10])

# Save model
model.save("model.json")
print("Model saved!")

# Load model
loaded_model = Network.load("model.json")
print("Model loaded!")

# Gradient Check
result = gradient_check(
    model,
    X_train[:5],
    y_train[:5]
)

print("Gradient Check:", result)
