from sklearn.neural_network import MLPClassifier

def create_model(num_classes):
    """
    Creates a scikit-learn Multi-Layer Perceptron (MLP) Classifier.
    Using early stopping to mimic validation monitoring.
    """
    # 28x28 = 784 inputs, classification mapping to num_classes output classes
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size=32,
        learning_rate_init=0.001,
        max_iter=40, # max epochs
        early_stopping=True,
        validation_fraction=0.2,
        random_state=42,
        verbose=True
    )
    return model
