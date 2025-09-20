import os
import cv2
import numpy as np
import torch
import time
from gtts import gTTS
from playsound import playsound
import threading
from ultralytics import RTDETR  # Import Baidu's RTDETR

class EchoStride:
    def __init__(self):
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # COCO dataset class names with enhanced priority and filtering
        self.priority_objects = [
            'person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 
            'traffic light', 'stop sign', 'bench', 'crosswalk'
        ]
        self.coco_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Load RTDETR model
        self.load_rtdetr()
        
        # Audio and notification settings
        self.audio_cooldown = 5  # Increased cooldown for more deliberate notifications
        self.last_audio_time = {}
        self.audio_thread = None
        self.is_speaking = False
        
        # Create temporary directory for audio files
        os.makedirs('temp_audio', exist_ok=True)
    
    def load_rtdetr(self):
        """Load and prepare Baidu's RTDETR model"""
        print("Loading RTDETR model...")
        self.rtdetr_model = RTDETR('/rtdetr-l.pt')  # Initialize RTDETR model
        
        # Load model weights, ignoring unexpected keys
        checkpoint = torch.load('/rtdetr-l.pt', map_location=self.device)
        if 'model' in checkpoint:  # Handle checkpoints with extra metadata
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        self.rtdetr_model.load_state_dict(state_dict, strict=False)
        
        # Set model overrides
        self.rtdetr_model.overrides['conf'] = 0.3  # NMS confidence threshold
        self.rtdetr_model.overrides['iou'] = 0.4  # NMS IoU threshold
        self.rtdetr_model.overrides['agnostic_nms'] = False  # NMS class-agnostic
        self.rtdetr_model.overrides['max_det'] = 1000  # Maximum number of detections per image
        self.rtdetr_model.overrides['classes'] = [0, 1, 2, 3, 5, 7, 9, 11, 13]  # Filter for priority objects
    
    def process_frame(self, frame):
        """Perform object detection using RTDETR"""
        # Dynamically select the device
        device = 0 if torch.cuda.is_available() else 'cpu'
        
        results = self.rtdetr_model.predict(frame, verbose=False, device=device)
        detections = []
        
        for detection in results:
            boxes = detection.boxes.xyxy
            classes = detection.boxes.cls
            confs = detection.boxes.conf
            
            for box, class_idx, conf in zip(boxes, classes, confs):
                if conf > 0.3:  # Confidence threshold
                    x1, y1, x2, y2 = map(int, box)
                    label = self.coco_names[int(class_idx)]
                    detections.append({
                        'box': [x1, y1, x2, y2],
                        'score': float(conf),
                        'label': label
                    })
        
        return detections
    
    def get_precise_spatial_description(self, box, frame_width, frame_height):
        """Enhanced spatial description with more precise language"""
        x1, y1, x2, y2 = box
        
        # Calculate center and dimensions
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        box_width = x2 - x1
        box_height = y2 - y1
        
        # Frame division for more precise positioning
        quarter_width = frame_width / 4
        quarter_height = frame_height / 4
        
        # Horizontal positioning
        if center_x < quarter_width:
            h_pos = "far left"
        elif center_x < frame_width / 2 - quarter_width:
            h_pos = "left"
        elif center_x > frame_width / 2 + quarter_width:
            h_pos = "right"
        elif center_x > frame_width - quarter_width:
            h_pos = "far right"
        else:
            h_pos = "center"
        
        # Vertical positioning
        if center_y < quarter_height:
            v_pos = "top"
        elif center_y > frame_height - quarter_height:
            v_pos = "bottom"
        else:
            v_pos = "middle"
        
        # Distance estimation
        size_ratio = (box_width * box_height) / (frame_width * frame_height)
        
        if size_ratio > 0.5:
            distance = "extremely close"
        elif size_ratio > 0.3:
            distance = "very close"
        elif size_ratio > 0.15:
            distance = "close"
        elif size_ratio > 0.05:
            distance = "moderate distance"
        else:
            distance = "far"
        
        # Construct descriptive spatial message
        spatial_desc = f"{distance} {h_pos}"
        if h_pos != "center":
            spatial_desc += f" and {v_pos}"
        
        return spatial_desc
    
    def generate_audio_guidance(self, detections, frame_width, frame_height):
        """Generate precise audio guidance for detected objects"""
        if self.is_speaking or not detections:
            return
        
        # Select most significant detection
        primary_detection = detections[0]
        
        # Get precise spatial description
        spatial_desc = self.get_precise_spatial_description(
            primary_detection['box'], 
            frame_width, 
            frame_height
        )
        
        # Create informative audio message
        audio_message = f"Attention: {primary_detection['label']} detected {spatial_desc}"
        
        # Trigger audio notification
        self._speak_guidance(audio_message)
    
    def _speak_guidance(self, text):
        """Thread-safe text-to-speech with improved control"""
        def speak_thread():
            try:
                self.is_speaking = True
                audio_file = f"temp_audio/guidance_{int(time.time())}.mp3"
                
                # Generate speech with clear, deliberate tone
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(audio_file)
                
                # Play audio
                playsound(audio_file)
                
                # Clean up audio file
                os.remove(audio_file)
            except Exception as e:
                print(f"Audio generation error: {e}")
            finally:
                self.is_speaking = False
        
        # Start speaking thread
        threading.Thread(target=speak_thread, daemon=True).start()
    
    def run(self):
        """Enhanced main processing loop"""
        # Open camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        # Get frame dimensions
        _, test_frame = cap.read()
        frame_height, frame_width = test_frame.shape[:2]
        
        print("Press 'q' to quit. EchoStride is actively scanning environment.")
        
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Frame capture failed")
                break
            
            # Perform object detection
            start_time = time.time()
            detections = self.process_frame(frame)
            
            # Visualization
            display_frame = frame.copy()
            for detection in detections:
                # Draw detection box
                box = detection['box']
                cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                
                # Add label
                label = f"{detection['label']} ({detection['score']:.2f})"
                cv2.putText(display_frame, label, (box[0], box[1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Performance metrics
            end_time = time.time()
            fps = 1 / (end_time - start_time)
            cv2.putText(display_frame, f"FPS: {fps:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('EchoStride: Intelligent Object Detection', display_frame)
            
            # Generate audio guidance
            if detections:
                self.generate_audio_guidance(detections, frame_width, frame_height)
            
            # Exit check
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Remove temporary audio directory
        try:
            os.rmdir('temp_audio')
        except:
            pass

if __name__ == "__main__":
    # Initialize and run EchoStride
    echo_stride = EchoStride()
    echo_stride.run()