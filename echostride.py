import os
import cv2
import numpy as np
import torch
import time
from gtts import gTTS
from playsound import playsound
import threading
from transformers import AutoProcessor,AutoModelForObjectDetection,DetrForObjectDetection, DetrImageProcessor
from torchvision.models.detection import ssd300_vgg16
import torchvision.transforms as T
from PIL import Image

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
            'person', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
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
        
        # Model and processing setup
        self.load_models()
        
        # Audio and notification settings
        self.audio_cooldown = 5  # Increased cooldown for more deliberate notifications
        self.last_audio_time = {}
        self.audio_thread = None
        self.is_speaking = False
        
        # Create temporary directory for audio files
        os.makedirs('temp_audio', exist_ok=True)
    
    def load_models(self):
        """Load and prepare object detection models with enhanced accuracy"""
        print("Loading object detection models...")
        
        # SSD Model
        self.ssd_model = ssd300_vgg16(pretrained=True)
        self.ssd_model.eval().to(self.device)
        self.ssd_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # DETR Model
        self.detr_processor = AutoProcessor.from_pretrained("IDEA-Research/detrex")
        self.detr_model =  AutoModelForObjectDetection.from_pretrained("IDEA-Research/detrex")
        self.detr_model.eval().to(self.device)
    
    def process_frame(self, frame):
        """Comprehensive object detection using multiple models"""
        # Convert frame to PIL Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # SSD Detection
        ssd_results = self._detect_with_ssd(img)
        
        # DETR Detection
        detr_results = self._detect_with_detr(img)
        
        # Merge and filter detections
        merged_results = self._merge_and_filter_detections(ssd_results, detr_results)
        
        return merged_results
    
    def _detect_with_ssd(self, img):
        """Perform object detection using SSD model"""
        img_tensor = self.ssd_transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            predictions = self.ssd_model(img_tensor)
        
        results = []
        for i in range(len(predictions[0]['boxes'])):
            box = predictions[0]['boxes'][i].cpu().numpy()
            score = predictions[0]['scores'][i].cpu().numpy()
            label_idx = predictions[0]['labels'][i].cpu().numpy()
            
            if score > 0.6 and label_idx-1 < len(self.coco_names):
                x1, y1, x2, y2 = box.astype(int)
                results.append({
                    'box': [x1, y1, x2, y2],
                    'score': float(score),
                    'label': self.coco_names[label_idx-1],
                    'model': 'SSD'
                })
        
        return results
    
    def _detect_with_detr(self, img):
        """Perform object detection using DETR model"""
        inputs = self.detr_processor(images=img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.detr_model(**inputs)
        
        target_sizes = torch.tensor([img.size[::-1]])
        results = self.detr_processor.post_process_object_detection(
            outputs, threshold=0.6, target_sizes=target_sizes.to(self.device)
        )[0]
        
        processed_results = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            if score > 0.6 and label < len(self.coco_names):
                x1, y1, x2, y2 = box.cpu().numpy().astype(int)
                processed_results.append({
                    'box': [x1, y1, x2, y2],
                    'score': float(score),
                    'label': self.coco_names[label],
                    'model': 'DETR'
                })
        
        return processed_results
    
    def _merge_and_filter_detections(self, ssd_results, detr_results):
        """Advanced merging and filtering of detection results"""
        # Combine results
        all_results = ssd_results + detr_results
        
        # Sort by confidence and size
        all_results.sort(key=lambda x: (x['score'], (x['box'][2]-x['box'][0])*(x['box'][3]-x['box'][1])), reverse=True)
        
        # Non-maximum suppression with enhanced filtering
        final_results = []
        for result in all_results:
            # Prioritize specific objects
            if result['label'] in self.priority_objects and result['score'] > 0.7:
                # Check for existing similar detections
                if not any(self._boxes_overlap(result['box'], existing['box']) for existing in final_results):
                    final_results.append(result)
            
            # Limit total detections
            if len(final_results) >= 3:
                break
        
        return final_results
    
    def _boxes_overlap(self, box1, box2, overlap_threshold=0.5):
        """Check if two bounding boxes overlap significantly"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right < x_left or y_bottom < y_top:
            return False
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union area
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - intersection_area
        
        # Calculate Intersection over Union (IoU)
        iou = intersection_area / union_area
        
        return iou > overlap_threshold
    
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