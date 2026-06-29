import os
import numpy as np
from PIL import Image
from sklearn.preprocessing import LabelEncoder
import joblib
import config
from src.preprocess import preprocess_image

def load_split_data(split_dir):
    """
    Loads images and labels from a split folder structure (e.g. dataset/train/ or dataset/test/).
    Returns image paths and list of string labels.
    """
    if not os.path.exists(split_dir):
        raise FileNotFoundError(f"Directory {split_dir} does not exist. Please generate/provide the dataset.")

    image_paths = []
    labels = []
    
    # Iterate through each folder (which represents a character class)
    for class_name in sorted(os.listdir(split_dir)):
        class_path = os.path.join(split_dir, class_name)
        if os.path.isdir(class_path):
            # Find all image files
            for file_name in os.listdir(class_path):
                if file_name.lower().endswith(tuple(config.ALLOWED_EXTENSIONS)):
                    image_paths.append(os.path.join(class_path, file_name))
                    labels.append(class_name)
                    
    return image_paths, labels

def load_data(train_dir, test_dir, label_encoder_path=None):
    """
    Loads, preprocesses, and encodes labels for the entire train and test split.
    Saves/loads LabelEncoder if path is provided.
    Returns: (X_train, y_train), (X_test, y_test), label_encoder
    """
    print("Loading image paths and labels...")
    train_paths, train_labels = load_split_data(train_dir)
    test_paths, test_labels = load_split_data(test_dir)
    
    if len(train_paths) == 0:
        raise ValueError(f"No training images found in {train_dir}.")
        
    print(f"Found {len(train_paths)} training images and {len(test_paths)} test images.")
    
    # Fit or load LabelEncoder
    label_encoder = LabelEncoder()
    # Combine labels to ensure all classes are captured
    all_labels = sorted(list(set(train_labels + test_labels)))
    label_encoder.fit(all_labels)
    
    if label_encoder_path:
        os.makedirs(os.path.dirname(label_encoder_path), exist_ok=True)
        joblib.dump(label_encoder, label_encoder_path)
        print(f"Saved LabelEncoder with {len(label_encoder.classes_)} classes to {label_encoder_path}")

    # Load and preprocess all images
    print("Processing training images...")
    X_train = []
    for idx, path in enumerate(train_paths):
        try:
            img = Image.open(path)
            # preprocess_image returns shape (28, 28, 1) and scales pixels to [0, 1]
            img_arr = preprocess_image(img)
            X_train.append(img_arr)
        except Exception as e:
            print(f"Skipping corrupt training image {path}: {e}")
            
    print("Processing test images...")
    X_test = []
    for idx, path in enumerate(test_paths):
        try:
            img = Image.open(path)
            img_arr = preprocess_image(img)
            X_test.append(img_arr)
        except Exception as e:
            print(f"Skipping corrupt test image {path}: {e}")
            
    X_train = np.array(X_train, dtype=np.float32)
    X_test = np.array(X_test, dtype=np.float32)
    
    # Transform labels to numerical format
    y_train = label_encoder.transform(train_labels[:len(X_train)])
    y_test = label_encoder.transform(test_labels[:len(X_test)])
    
    return (X_train, y_train), (X_test, y_test), label_encoder
