import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
TEST_DIR = os.path.join(DATASET_DIR, 'test')

# Model output paths
MODELS_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'cnn_model.h5')
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, 'label_encoder.pkl')
HISTORY_PATH = os.path.join(MODELS_DIR, 'training_history.pkl')

# Visualization paths
IMAGES_DIR = os.path.join(BASE_DIR, 'images')
ACCURACY_PLOT_PATH = os.path.join(IMAGES_DIR, 'accuracy.png')
LOSS_PLOT_PATH = os.path.join(IMAGES_DIR, 'loss.png')
PREDICTION_PLOT_PATH = os.path.join(IMAGES_DIR, 'prediction.png')

# Model parameters
IMG_WIDTH = 28
IMG_HEIGHT = 28
CHANNELS = 1 # Grayscale

# Training parameters
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
VAL_SPLIT = 0.2

# Flask Web App configuration
UPLOAD_DIR = os.path.join(BASE_DIR, 'app', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def init_directories():
    """Create all necessary directories if they do not exist."""
    directories = [
        TRAIN_DIR,
        TEST_DIR,
        MODELS_DIR,
        IMAGES_DIR,
        UPLOAD_DIR
    ]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            print(f"Created directory: {directory}")
