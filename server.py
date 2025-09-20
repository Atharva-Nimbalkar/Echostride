import os
import cv2
import numpy as np
import base64
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from echostride import EchoStride

app = Flask(__name__)
CORS(app)

# Initialize EchoStride
echo_stride = EchoStride()

@app.route('/detect', methods=['POST'])
def detect_objects():
    try:
        # Receive base64 encoded image
        image_data = request.json.get('image')
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(',')[1])
        image_np = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        
        # Perform detection
        detections = echo_stride.process_frame(frame)
        
        # Convert detections to JSON serializable format
        result = []
        for detection in detections:
            result.append({
                'label': detection['label'],
                'confidence': float(detection['score']),
                'box': detection['box']
            })
        
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'device': str(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)