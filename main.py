import os
import argparse
import config

def main():
    # Setup CLI Argument Parser
    parser = argparse.ArgumentParser(
        description="Handwritten Character Recognition CLI. Run pipeline tasks easily."
    )
    
    parser.add_argument(
        '--generate', action='store_true',
        help="Generate a synthetic dataset of handwritten-like character images."
    )
    parser.add_argument(
        '--train', action='store_true',
        help="Train the CNN model on the generated dataset."
    )
    parser.add_argument(
        '--evaluate', action='store_true',
        help="Evaluate the trained CNN model on the test dataset."
    )
    parser.add_argument(
        '--predict', type=str, metavar='IMAGE_PATH',
        help="Run inference on a single image file."
    )
    parser.add_argument(
        '--app', action='store_true',
        help="Launch the Flask web application."
    )
    
    args = parser.parse_args()
    
    # Initialize basic directories
    config.init_directories()

    # Determine action
    if args.generate:
        from src.utils import generate_synthetic_dataset
        generate_synthetic_dataset()
        
    elif args.train:
        from src.train import train_model
        train_model()
        
    elif args.evaluate:
        from src.evaluate import evaluate_model
        evaluate_model()
        
    elif args.predict:
        from src.predict import get_predictor
        image_path = args.predict
        if not os.path.exists(image_path):
            print(f"Error: Image path '{image_path}' does not exist.")
            return
            
        print(f"Predicting character for: {image_path}")
        try:
            predictor = get_predictor()
            results = predictor.predict(image_path)
            print("\nPrediction Results:")
            print(f"  Class Name: {results['predicted_class']}")
            print(f"  Confidence: {results['confidence'] * 100:.2f}%")
            print("  Top 3 Probability breakdown:")
            for label, prob in results['probabilities'].items():
                print(f"    - {label}: {prob * 100:.2f}%")
        except Exception as e:
            print(f"Prediction failed: {e}")
            
    elif args.app:
        from app.app import start_server
        start_server()
        
    else:
        # Default action: show help, and prompt options
        print("=" * 60)
        print("       HANDWRITTEN CHARACTER RECOGNITION PIPELINE       ")
        print("=" * 60)
        print("No specific command-line argument was provided.")
        print("\nAvailable options:")
        print("  1. Generate synthetic dataset:   python main.py --generate")
        print("  2. Train the CNN model:          python main.py --train")
        print("  3. Evaluate on test split:       python main.py --evaluate")
        print("  4. Predict a character:          python main.py --predict <path>")
        print("  5. Start Flask prediction app:   python main.py --app")
        print("\nStarting the Flask web application as default action...")
        print("=" * 60)
        
        from app.app import start_server
        start_server()

if __name__ == "__main__":
    main()
