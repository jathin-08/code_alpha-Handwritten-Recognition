import os
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, log_loss
import config
from src.data_loader import load_split_data
from src.preprocess import preprocess_image
from PIL import Image

def evaluate_model():
    """
    Evaluates the trained MLP model against the test dataset:
    1. Loads the test set and preprocessing pipeline.
    2. Loads the model and label encoder.
    3. Runs evaluation metrics and outputs classification report.
    """
    print("Starting model evaluation...")
    
    # Check if files exist
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at {config.MODEL_PATH}. Please train the model first.")
    if not os.path.exists(config.LABEL_ENCODER_PATH):
        raise FileNotFoundError(f"Label encoder not found at {config.LABEL_ENCODER_PATH}. Please train the model first.")

    # 1. Load label encoder and model
    print("Loading model and label encoder...")
    # Load using joblib since it is a scikit-learn MLP Classifier
    model = joblib.load(config.MODEL_PATH)
    label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
    classes = label_encoder.classes_
    
    # 2. Load and preprocess test data
    print("Loading test data...")
    try:
        test_paths, test_labels_str = load_split_data(config.TEST_DIR)
    except FileNotFoundError as e:
        print(f"Error loading test folder: {e}")
        return
        
    if not test_paths:
        print("No test images found.")
        return

    X_test = []
    y_true = []
    
    for path, label in zip(test_paths, test_labels_str):
        try:
            img = Image.open(path)
            img_arr = preprocess_image(img)
            X_test.append(img_arr)
            y_true.append(label)
        except Exception as e:
            print(f"Skipping corrupted image {path}: {e}")
            
    X_test = np.array(X_test, dtype=np.float32)
    y_true_encoded = label_encoder.transform(y_true)
    
    # Flatten test set for MLP model (from (N, 28, 28, 1) to (N, 784))
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    # 3. Evaluate model accuracy & loss
    print("Running evaluation on test set...")
    accuracy = model.score(X_test_flat, y_true_encoded)
    
    # Calculate log loss on test set
    predictions_proba = model.predict_proba(X_test_flat)
    loss = log_loss(y_true_encoded, predictions_proba, labels=np.arange(len(classes)))
    
    print(f"Test Loss (Cross-Entropy): {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    # 4. Detailed classification report
    y_pred_encoded = model.predict(X_test_flat)
    
    # Class labels mapping
    report = classification_report(
        y_true_encoded, 
        y_pred_encoded, 
        target_names=[str(c) for c in classes]
    )
    
    print("\nClassification Report:\n")
    print(report)
    
    # Save evaluation report to files
    eval_text_path = os.path.join(config.MODELS_DIR, "evaluation_report.txt")
    with open(eval_text_path, "w") as f:
        f.write(f"=== Model Evaluation Report ===\n")
        f.write(f"Test Loss (Cross-Entropy): {loss:.4f}\n")
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
    print(f"Saved text report to {eval_text_path}")
    
    # Generate a Confusion Matrix visualization
    try:
        import matplotlib.pyplot as plt
        cm = confusion_matrix(y_true_encoded, y_pred_encoded)
        plt.figure(figsize=(12, 10))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
        
        # Add labels to grid
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    plt.text(j, i, format(cm[i, j], 'd'),
                             horizontalalignment="center",
                             color="white" if cm[i, j] > thresh else "black",
                             fontsize=8)
                             
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        cm_path = os.path.join(config.IMAGES_DIR, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"Saved confusion matrix plot to: {cm_path}")
    except Exception as e:
        print(f"Could not generate confusion matrix plot: {e}")

if __name__ == "__main__":
    evaluate_model()
