import os
import re
import base64
from io import BytesIO
from PIL import Image
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import config
from src.predict import get_predictor

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = config.UPLOAD_DIR
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Initialize upload dir and predictor
config.init_directories()
# Warm up/load the predictor singleton at startup
try:
    predictor = get_predictor()
except Exception as e:
    print(f"Warning: Predictor could not be loaded at startup: {e}")

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in config.ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    predictor = get_predictor()
    if predictor.model is None:
        return jsonify({
            'success': False,
            'error': 'Model has not been trained yet. Please run training first (python main.py --train).'
        }), 500

    # 1. Check if this is a canvas drawing (base64 image data)
    if request.is_json:
        data = request.get_json()
        if 'image' in data:
            try:
                # The image data is in format: data:image/png;base64,iVBORw0KGgoAAAANSU...
                img_data = data['image']
                # Remove header prefix
                img_str = re.sub('^data:image/.+;base64,', '', img_data)
                # Decode base64
                img_bytes = base64.b64decode(img_str)
                # Open with PIL
                img = Image.open(BytesIO(img_bytes))
                
                # Predict
                result = predictor.predict(img)
                return jsonify({
                    'success': True,
                    'prediction': result['predicted_class'],
                    'confidence': result['confidence'],
                    'probabilities': result['probabilities']
                })
            except Exception as e:
                return jsonify({'success': False, 'error': f'Failed to process drawing: {str(e)}'}), 400

    # 2. Check if this is a file upload
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No image file or drawing data received.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'Empty filename.'}), 400
        
    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Predict
            result = predictor.predict(filepath)
            
            # Clean up uploaded file immediately (optional, keeps space clean)
            try:
                os.remove(filepath)
            except Exception:
                pass
                
            return jsonify({
                'success': True,
                'prediction': result['predicted_class'],
                'confidence': result['confidence'],
                'probabilities': result['probabilities']
            })
        except Exception as e:
            return jsonify({'success': False, 'error': f'Failed to process uploaded image: {str(e)}'}), 500
            
    return jsonify({'success': False, 'error': 'Invalid file type. Allowed formats: PNG, JPG, JPEG'}), 400


def start_server():
    """Launches the Flask web server."""
    print("Launching Flask Web Application...")
    app.run(host='127.0.0.1', port=5000, debug=True)

if __name__ == '__main__':
    start_server()
