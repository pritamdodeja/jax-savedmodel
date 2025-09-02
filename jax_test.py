# For saving the model
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax  # A popular optimization library for JAX
import tensorflow as tf
from jax.experimental import jax2tf

print("Using JAX version:", jax.__version__)
print("Using TensorFlow version:", tf.__version__)
print("Using Optax version:", optax.__version__)

# --- 1. Data Generation ---
# Let's create some simple data for y = 2x_1 - 3x_2 + 5
true_w = np.array([[2.0], [-3.0]])
true_b = 5.0
num_examples = 1000

# Generate random input data
key = jax.random.PRNGKey(42)
x_key, noise_key = jax.random.split(key)
X = jax.random.normal(x_key, (num_examples, 2))

# Generate corresponding labels with some noise
noise = jax.random.normal(noise_key, (num_examples, 1)) * 0.1
y = jnp.dot(X, true_w) + true_b + noise

print("\n--- Data Generation ---")
print(f"Input data shape (X): {X.shape}")
print(f"Label data shape (y): {y.shape}")

# --- 2. Create a tf.data Pipeline ---
batch_size = 32
dataset = tf.data.Dataset.from_tensor_slices((X, y))
dataset = dataset.shuffle(buffer_size=num_examples).batch(batch_size)

print("\n--- tf.data Pipeline ---")
print("Created a tf.data.Dataset object.")
# Inspect one batch
for x_batch, y_batch in dataset.take(1):
  print(f"One batch of X has shape: {x_batch.shape}")
  print(f"One batch of y has shape: {y_batch.shape}")


# --- 3. JAX Model, Loss, and Update Step ---
# Define the same simple linear model
def linear_model(params, x):
  return jnp.dot(x, params['w']) + params['b']

# Define the loss function (Mean Squared Error)
def mse_loss(params, x, y_true):
  y_pred = linear_model(params, x)
  return jnp.mean((y_pred - y_true)**2)

# Define the update step for training
# This function calculates loss, computes gradients, and applies updates
@jax.jit
def update_step(params, opt_state, x, y):
  # Calculate the loss and gradients
  loss, grads = jax.value_and_grad(mse_loss)(params, x, y)
  # Update the parameters and optimizer state
  updates, opt_state = optimizer.update(grads, opt_state)
  params = optax.apply_updates(params, updates)
  return params, opt_state, loss


# --- 4. The JAX Training Loop ---
# Initialize the model's parameters randomly
w_key, b_key = jax.random.split(key, 2)
params = {
    'w': jax.random.normal(w_key, (2, 1)),
    'b': jax.random.normal(b_key, (1,))
}

# Initialize the optimizer
learning_rate = 0.01
optimizer = optax.adam(learning_rate)
opt_state = optimizer.init(params)

print("\n--- JAX Training ---")
print("Initial random parameters:")
print(params)

# Training loop
epochs = 100
for epoch in range(epochs):
  epoch_loss = 0.0
  # *** Bridge from tf.data to JAX ***
  # We use .as_numpy_iterator() to feed the TF pipeline into the JAX loop
  for x_batch, y_batch in dataset.as_numpy_iterator():
    params, opt_state, loss = update_step(params, opt_state, x_batch, y_batch)
    epoch_loss += loss

  avg_loss = epoch_loss / len(dataset)
  if (epoch + 1) % 2 == 0:
    print(f"Epoch {epoch+1:2d}, Avg Loss: {avg_loss:.4f}")

print("\nTraining complete. Final trained parameters:")
print(params)
print(f"(Ground truth was w=[[2.], [-3.]], b=5.0)")


# --- 5. Convert Trained JAX Model to TensorFlow ---
# The function to convert is the simple forward pass
tf_predict_function = jax2tf.convert(
    linear_model,
    with_gradient=False,
    polymorphic_shapes=[None, '(b, 2)'] # params, input_x
)

# Create a tf.Module to wrap the function and trained parameters
class JaxTrainedModule(tf.Module):
    def __init__(self, params):
        super(JaxTrainedModule, self).__init__()
        # Convert JAX params to TensorFlow variables. This is important for saving.
        self.params = tf.nest.map_structure(tf.Variable, params)

    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 2], dtype=tf.float32)
    ])
    def __call__(self, x):
        # The converted function expects a dictionary of tensors
        return tf_predict_function(self.params, x)

# Instantiate the module with our final trained JAX parameters
tf_model = JaxTrainedModule(params)

# Test the converted model on a sample
test_input = np.array([[1.0, 1.0], [2.0, 3.0]], dtype=np.float32)
tf_output = tf_model(test_input)

print("\n--- Conversion and Verification ---")
print("Converted model prediction on test data:")
print(tf_output.numpy())

# Expected output for [[1,1], [2,3]] with true_w/b is [[4], [0]]
# Our model's output should be very close.

# --- 6. Save the model in SavedModel format ---
model_dir = './my_jax_model'
tf.saved_model.save(tf_model, model_dir)

print(f"\nModel successfully saved in SavedModel format at: {model_dir}")
print(f"You can inspect it with: !saved_model_cli show --dir {model_dir} --all")
