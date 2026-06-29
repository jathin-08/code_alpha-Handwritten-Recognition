# Handwritten Character Recognition System

A modern end-to-end Machine Learning pipeline and Flask web application for identifying handwritten alphanumeric characters (digits 0-9 and capital letters A-Z). The project incorporates a Convolutional Neural Network (CNN) built with TensorFlow/Keras and features a responsive drawing board interface for real-time inference.

---

## 🚀 Features

- **End-to-End ML Pipeline**: Seamless data loading, preprocessing, model definition, training, evaluation, and single-image prediction.
- **Auto-Generating Synthetic Dataset**: Can generate a robust training and testing set using system fonts with random rotations, translations, and noise (making the system fully runnable out-of-the-box).
- **CNN Architecture**: Powerful deep learning classifier featuring Batch Normalization, Dropout, and multiple Convolutional layers.
- **Interactive Web App**: A stunning dark-themed, glassmorphic dashboard where you can:
  - Draw a character on an interactive drawing canvas with instant recognition.
  - Upload character images directly from your disk.
  - View real-time probability bar charts of top predictions.

---

## 📂 Project Structure

```
Handwritten-Character-Recognition/
│
├── dataset/                    # Dataset split directory
│   ├── train/                  # Subdirectories for each character class
│   ├── test/                   # Subdirectories for testing
│   └── README.md               # Dataset details and custom data instructions
│
├── notebooks/                  # Interactive experimentation notebooks
│   └── Character_Recognition.ipynb
│
├── models/                     # Saved model checkpoints and mappings
│   ├── cnn_model.h5            # Trained Keras model
│   ├── label_encoder.pkl       # Saved scikit-learn LabelEncoder
│   └── training_history.pkl    # Serialized training logs
│
├── src/                        # Machine learning source package
│   ├── __init__.py
│   ├── data_loader.py          # Custom image loading and label encoder logic
│   ├── preprocess.py           # Image grayscaling, auto-inversion, normalization
│   ├── model.py                # CNN sequential network layers definition
│   ├── train.py                # Training loop script
│   ├── evaluate.py             # Accuracy/loss and classification metrics evaluator
│   ├── predict.py              # Single-image inference module
│   └── utils.py                # Synthetic dataset creator and chart plotter
│
├── app/                        # Flask Web Application
│   ├── app.py                  # API endpoints, image uploading & drawing routing
│   ├── templates/
│   │     └── index.html        # Premium glassmorphic interface HTML
│   ├── static/
│   │     ├── style.css         # Modern styling, animations, responsive design
│   │     └── script.js         # Canvas mouse/touch events and API fetch communication
│   └── uploads/                # Temporary directory for uploaded images
│
├── images/                     # Generated training plots and visual assets
│   ├── accuracy.png            # Model training accuracy plot
│   └── loss.png                # Model training loss plot
│
├── requirements.txt            # System python dependencies
├── .gitignore                  # Git excluded file patterns
├── config.py                   # Central configurations and parameters
└── main.py                     # Entry point for pipeline tasks
```

---

## 🛠️ Installation & Setup

1. **Clone or navigate** to the project directory:
   ```bash
   cd code_alpha-3
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 📈 Running the Pipeline

You can run individual parts of the system using the `main.py` entry script.

### 1. Generate Synthetic Dataset
If you do not have a custom dataset, generate 50 training images and 15 test images per character automatically:
```bash
python main.py --generate
```

### 2. Train the CNN Model
Train the neural network on the generated dataset. This compiles the CNN, trains for the configured number of epochs, saves the best weights, and writes the accuracy/loss plots to the `images/` directory:
```bash
python main.py --train
```

### 3. Evaluate the Model
Evaluate performance against the test split. This generates a detailed classification report (precision, recall, f1-score) and saves it to `models/evaluation_report.txt`, alongside a confusion matrix plot:
```bash
python main.py --evaluate
```

### 4. Single-Image Prediction
Perform prediction on any custom PNG/JPG image:
```bash
python main.py --predict path/to/your/image.png
```

---

## 🖥️ Launching the Web App

Start the interactive Flask application:
```bash
python main.py --app
```
Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your web browser.

- Draw directly on the drawing board to see the model predict characters in real-time.
- Or, select the **Upload Image** tab to try predictions on pre-saved files.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
