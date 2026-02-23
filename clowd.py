import numpy as np

# 1. Define the tanh activation function
def tanh(x):
    return np.tanh(x)

# 2. Setup Network Parameters
# Assuming an input size of 3 and a hidden layer of 2 for demonstration
input_size = 3
hidden_size = 2
output_size = 1

# Inputs (Example values)
X = np.array([0.5, -0.2, 0.1])

# Biases as specified
b1 = 0.5
b2 = 0.7

# 3. Initialize weights randomly from interval [-0.5, 0.5]
# Formula: (high - low) * random_sample() + low
weights_hidden = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
weights_output = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))

# 4. Forward Pass
# Layer 1 (Hidden Layer)
z1 = np.dot(X, weights_hidden) + b1
a1 = tanh(z1)

# Layer 2 (Output Layer)
z2 = np.dot(a1, weights_output) + b2
output = tanh(z2)

# 5. Print the output
print("--- Network Weights ---")
print(f"Hidden Weights:\n{weights_hidden}")
print(f"Output Weights:\n{weights_output}")
print("\n--- Network Result ---")
print(f"Final Output: {output[0]}")