import numpy as np
import random

def sigmoid(z):
    
    z = np.clip(z, -500, 500)  # this is to prevent overflowww
    return 1.0 / (1.0 + np.exp(-z))

def prime_sigmoid(x):
    # this is the derivative of the sigmoid function   
    return sigmoid(x) * (1-sigmoid(x))

class NeuralNet:
    def __init__(self, layers):
    
        # layers should be a list or a np_array [x1,x2...xn] where x1 should be no
        # of nodes in input layer, xn for output layer and rest for hidden layers
        
        self.num_layers = len(layers)
        self.layers = layers
        self.biases = [np.random.randn(y,1) for y in layers[1:]]
        self.weights = [np.random.randn(y,x) for x,y in zip(layers[:-1], layers[1:])]   
        
    def feedforward(self, inp):
        
    # Gives the output of the network for any given input in    
        activation = inp
        for bias,weights in zip(self.biases, self.weights):
            weighted_sum = np.dot(weights, activation) + bias
            activation = sigmoid(weighted_sum)
            
        return activation
    
    
    def train(self, training_data, epochs, mini_batch_size,*,alpha, test_data=None):
        
        # training data should be a list or a numpy array of (input, expected_output)
        
        
        num_test_examples = len(test_data) if test_data else 0
        n = len(training_data)
        self.alpha = alpha
        for epoch in range(epochs):
            random.shuffle(training_data)
            
        # split data into mini batches
            mini_batches = [
                training_data[start:start+mini_batch_size] for start in range(0,n,mini_batch_size)
                ]
            
        # process each batch in a mini-batch  
            for batch in mini_batches:
                self.update_mini_batch(batch) 
           
        
            if test_data:
                correct_predictions = self._evaluate_accuracy(test_data)
                print(f"Epoch {epoch}: {correct_predictions} / {num_test_examples} correct")
            else:
                print(f"Epoch {epoch} complete")
    
    def update_mini_batch(self, mini_batch):
        # Initialize the gradients
        delta_bias = [np.zeros(bias.shape) for bias in self.biases]
        delta_weights = [np.zeros(weights.shape) for weights in self.weights]
        
        # Accumulate gradients for each example in the batch
        for input_data, expected_output in mini_batch:
            gradient_bias, gradient_weights = self._evaluate_gradients(input_data, expected_output)
            
            delta_bias = [
                total + gradient for total, gradient in zip(delta_bias, gradient_bias)
            ]
            delta_weights = [
                total + gradient for total, gradient in zip(delta_weights, gradient_weights)
            ]
        
        # Update weights and biases using averaged gradients
        n = len(mini_batch)
        self.weights = [
            weights - (self.alpha/n)*gradient 
            for weights, gradient in zip(self.weights, delta_weights)
        ]
        self.biases = [ 
            bias - (self.alpha/n) * gradient 
            for bias, gradient in zip(self.biases, delta_bias)
        ]
            
        
    def _evaluate_gradients(self, input_data, expected_output):
        bias_gradient = [np.zeros(bias.shape) for bias in self.biases]
        weight_gradient = [np.zeros(weight.shape) for weight  in self.weights]
        
        current_activation = input_data
      # store activations and weighted sums for each layer  
        activation = [input_data]
        weighted_sums = []
        
        # FORWARD PASS
        for bias, weight in zip(self.biases, self.weights):
            weighted_sum = np.dot(weight, current_activation) + bias
            weighted_sums.append(weighted_sum)
            
            current_activation = sigmoid(weighted_sum)
            activation.append(current_activation)
        
        # BACKWARD PASS - moved outside the forward pass loop
        output_error = self._calculate_error(activation[-1], expected_output, weighted_sums[-1])
        bias_gradient[-1] = output_error
        weight_gradient[-1] = np.dot(output_error, activation[-2].transpose())
            
        for layer in range(2,self.num_layers):
            weighted_sum = weighted_sums[-layer]
            activation_derivative = prime_sigmoid(weighted_sum)
            
            
            # calculate error for this layerr
            error = np.dot(self.weights[-layer + 1].transpose(), output_error) * activation_derivative
            
            bias_gradient[-layer] = error
            weight_gradient[-layer] = np.dot(error, activation[-layer - 1].transpose())
            
            output_error = error  # Propagate error backwards
            
        return bias_gradient, weight_gradient
    
    
    def _evaluate_accuracy(self, test_data):
        test_results = [
            (np.argmax(self.feedforward(input_data)), np.argmax(expected_output))
            for input_data, expected_output in test_data
        ]
        
        return sum(1 for predicted, expected in test_results 
                  if predicted == expected)
    
    def _calculate_error(self, actual_output, expected_output, weighted_sum):
        cost_derivative = actual_output - expected_output
        activation_derivative = prime_sigmoid(weighted_sum)
        return cost_derivative * activation_derivative
    
    


# Example usage:
if __name__ == "__main__":
    # Create a simple 3-layer network
    network = NeuralNet([2, 3, 1])
    
    # Example training data for XOR problem
    training_data = [
        (np.array([[0], [0]]), np.array([[0]])),
        (np.array([[0], [1]]), np.array([[1]])),
        (np.array([[1], [0]]), np.array([[1]])),
        (np.array([[1], [1]]), np.array([[0]])),
    ]
    
    # Train the network
    network.train(training_data, epochs=1000, mini_batch_size=4, alpha=3.0)
    
    # Test the network
    for input_data, expected in training_data:
        prediction = network.feedforward(input_data)
        print(f"Input: {input_data.flatten()}, Expected: {expected[0][0]}, Got: {prediction[0][0]:.3f}")