import os
import cv2
import numpy as np
import torch
import time
from gtts import gTTS
import winsound  # Use winsound instead of playsound
import threading
from transformers import DetrForObjectDetection, DetrImageProcessor
from PIL import Image
import urllib.request
import zipfile
import shutil

class EchoStride:
    def __init__(self):
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # COCO dataset class names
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
        
        # Setup models and processors
        self.setup_models()
        
        # Audio notification settings
        self.audio_cooldown = 5
        self.last_audio_time = {}
        self.is_speaking = False
        
        # Detection calibration and correction
        self.known_objects = {}
        self.detection_history = []
        self.history_size = 10
        self.voting_threshold = 0.7
        
        # Create temporary directory for audio files
        os.makedirs('temp_audio', exist_ok=True)
    
    def setup_models(self):
        """Setup high-accuracy object detection model configuration"""
        try:
            print("Loading DETR model with high accuracy configuration...")
            # Use DETR with ResNet-101 backbone for better accuracy
            model_name = "facebook/detr-resnet-101"
            self.processor = DetrImageProcessor.from_pretrained(model_name)
            self.model = DetrForObjectDetection.from_pretrained(model_name)
            
            # Set model to evaluation mode and move to device
            self.model.eval().to(self.device)
            
            # Refined confidence thresholds with higher base values
            self.confidence_thresholds = {
                'person': 0.7,     # Higher threshold for people detection
                'dog': 0.75,       # Higher threshold to prevent false positives
                'car': 0.65,
                'bicycle': 0.65,
                'motorcycle': 0.65,
                'truck': 0.65,
                'bus': 0.65,
                'base': 0.7        # Higher base threshold for all other objects
            }
            
            print("Model loaded successfully with enhanced accuracy settings.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_frame(self, frame):
        """Enhanced preprocessing for better feature extraction"""
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Normalize image
        rgb_frame = rgb_frame.astype(np.float32) / 255.0
        
        # Apply advanced CLAHE contrast enhancement
        lab = cv2.cvtColor((rgb_frame * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced_lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray((enhanced * 255).astype(np.uint8))
        return pil_image
    
    def detect_objects(self, frame):
        """High-precision object detection with enhanced filtering"""
        try:
            pil_image = self.preprocess_frame(frame)
            
            # Process image with optimal settings
            inputs = self.processor(
                images=pil_image,
                return_tensors="pt",
                do_resize=True,
                size={"height": 800, "width": 800},  # Standard DETR resolution
                do_normalize=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Process results with strict filtering
            target_size = torch.tensor([pil_image.size[::-1]]).to(self.device)
            results = self.processor.post_process_object_detection(
                outputs,
                target_sizes=target_size,
                threshold=0.3  # Lower initial threshold for more candidates
            )[0]
            
            detections = []
            used_boxes = []
            
            scores = results["scores"].cpu().numpy()
            boxes = results["boxes"].cpu().numpy()
            labels = results["labels"].cpu().numpy()
            
            # Sort by confidence score
            indices = np.argsort(scores)[::-1]
            
            for idx in indices:
                score_val = float(scores[idx])
                label_idx = int(labels[idx])
                
                if label_idx >= len(self.coco_names):
                    continue
                
                label = self.coco_names[label_idx]
                threshold = self.confidence_thresholds.get(label, self.confidence_thresholds['base'])
                
                # Extra strict threshold for person detection
                if label == 'person':
                    threshold = max(threshold, 0.7)
                
                if score_val < threshold:
                    continue
                
                box = boxes[idx].astype(int)
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1), max(0, y1)
                box_width = x2 - x1
                box_height = y2 - y1
                
                # Enhanced size validation
                size_ratio = (box_width * box_height) / (frame.shape[0] * frame.shape[1])
                min_size_ratio = 0.02 if label == 'person' else 0.01  # Stricter size requirements
                
                if size_ratio < min_size_ratio:
                    continue
                    
                current_box = [x1, y1, x2, y2]
                
                # Strict overlap checking
                valid_detection = True
                for used_box in used_boxes:
                    if self.calculate_iou(current_box, used_box) > 0.6:  # Lower IoU threshold for stricter filtering
                        valid_detection = False
                        break
                
                if not valid_detection:
                    continue
                
                used_boxes.append(current_box)
                
                detections.append({
                    'box': current_box,
                    'score': score_val,
                    'label': label,
                    'raw_label_idx': label_idx,
                    'size_ratio': size_ratio
                })
            
            return self.apply_consistency(detections, frame.shape[1], frame.shape[0])
        except Exception as e:
            print(f"Detection error: {e}")
            return []
    
    def apply_consistency(self, current_detections, frame_width, frame_height):
        """Apply enhanced multi-frame consistency with stricter validation"""
        self.detection_history.append(current_detections)
        
        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)
        
        if len(self.detection_history) < 3:
            return current_detections
        
        consistent_detections = []
        
        for curr_det in current_detections:
            curr_box = curr_det['box']
            curr_label = curr_det['label']
            
            # Find matching detections in history
            matches = []
            for past_frame in self.detection_history[:-1]:
                for past_det in past_frame:
                    iou = self.calculate_iou(curr_box, past_det['box'])
                    if iou > 0.6:  # Stricter IoU threshold
                        matches.append(past_det)
            
            if len(matches) >= 2:
                # Count label occurrences with confidence weighting
                label_scores = {}
                for det in matches:
                    label = det['label']
                    if label not in label_scores:
                        label_scores[label] = {'count': 0, 'total_score': 0}
                    label_scores[label]['count'] += 1
                    label_scores[label]['total_score'] += det['score']
                
                # Find most consistent label
                best_label = curr_label
                max_confidence = 0
                
                for label, stats in label_scores.items():
                    avg_score = stats['total_score'] / stats['count']
                    confidence = stats['count'] * avg_score
                    
                    if confidence > max_confidence and stats['count'] >= len(matches) * 0.6:
                        max_confidence = confidence
                        best_label = label
                
                # Only correct if we're very confident about the change
                if best_label != curr_label and max_confidence > 0.8:
                    curr_det['original_label'] = curr_label
                    curr_det['label'] = best_label
            
            consistent_detections.append(curr_det)
        
        return consistent_detections
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Calculate intersection area
        x_left = max(x1_1, x1_2)
        y_top = max(y1_1, y1_2)
        x_right = min(x2_1, x2_2)
        y_bottom = min(y2_1, y2_2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate box areas
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calculate IoU
        iou = intersection_area / float(box1_area + box2_area - intersection_area)
        
        return iou
    
    def get_spatial_description(self, box, frame_width, frame_height):
        """Generate spatial description for detected object"""
        x1, y1, x2, y2 = box
        
        # Calculate center and size
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        box_width = x2 - x1
        box_height = y2 - y1
        
        # Horizontal position
        if center_x < frame_width * 0.25:
            h_pos = "far left"
        elif center_x < frame_width * 0.4:
            h_pos = "left"
        elif center_x > frame_width * 0.75:
            h_pos = "far right"
        elif center_x > frame_width * 0.6:
            h_pos = "right"
        else:
            h_pos = "center"
        
        # Vertical position
        if center_y < frame_height * 0.25:
            v_pos = "top"
        elif center_y > frame_height * 0.75:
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
            distance = "at moderate distance"
        else:
            distance = "far away"
        
        # Build description
        spatial_desc = f"{distance}, {h_pos}"
        if h_pos != "center":
            spatial_desc += f" and {v_pos}"
        
        return spatial_desc
    
    def generate_audio_guidance(self, detections, frame_width, frame_height):
        """Generate audio guidance for detected objects"""
        if self.is_speaking or not detections:
            return
        
        current_time = time.time()
        
        # Select most significant detection
        primary_detection = detections[0]
        label = primary_detection['label']
        
        # Check cooldown for this object type
        if label in self.last_audio_time and current_time - self.last_audio_time[label] < self.audio_cooldown:
            return
        
        # Get spatial description
        spatial_desc = self.get_spatial_description(
            primary_detection['box'], 
            frame_width, 
            frame_height
        )
        
        # Create audio message
        audio_message = f"Attention: {label} detected {spatial_desc}"
        
        # Update last notification time
        self.last_audio_time[label] = current_time
        
        # Trigger audio notification
        self._speak_guidance(audio_message)
    
    def _speak_guidance(self, text):
        """Generate and play speech notification using winsound"""
        def speak_thread():
            try:
                self.is_speaking = True
                audio_file = f"temp_audio/guidance_{int(time.time())}.wav"  # Use WAV instead of MP3
                
                # Generate speech
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(audio_file)
                
                # Play audio using winsound
                try:
                    winsound.PlaySound(audio_file, winsound.SND_FILENAME)
                except Exception as e:
                    print(f"Playback error: {e}")
                
                # Clean up audio file
                try:
                    os.remove(audio_file)
                except:
                    pass
            except Exception as e:
                print(f"Audio error: {e}")
            finally:
                self.is_speaking = False
        
        # Start speaking thread
        threading.Thread(target=speak_thread, daemon=True).start()
    
    def visualize_detections(self, frame, detections, show_corrections=True):
        """Visualize detections on frame with optional correction information"""
        display_frame = frame.copy()
        
        # Draw each detection
        for detection in detections:
            box = detection['box']
            score = detection['score']
            label = detection['label']
            
            # Determine color based on confidence
            if score > 0.8:
                color = (0, 255, 0)  # Green for high confidence
            elif score > 0.6:
                color = (0, 255, 255)  # Yellow for medium confidence
            else:
                color = (0, 165, 255)  # Orange for lower confidence
            
            # Draw bounding box
            cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            
            # Prepare label text
            label_text = f"{label} ({score:.2f})"
            
            # Show correction information if available and enabled
            if show_corrections and 'original_label' in detection:
                label_text += f" [corrected from: {detection['original_label']}]"
                # Draw a special marker for corrected labels
                cv2.drawMarker(display_frame, (box[0], box[1]), (0, 0, 255), 
                                markerType=cv2.MARKER_STAR, markerSize=10, thickness=2)
            
            # Draw label text
            cv2.rectangle(display_frame, (box[0], box[1]-20), (box[0] + len(label_text)*9, box[1]), color, -1)
            cv2.putText(display_frame, label_text, (box[0], box[1]-5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return display_frame
    
    def run(self):
        """Main processing loop"""
        # Open camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return
        
        # Get frame dimensions
        _, test_frame = cap.read()
        frame_height, frame_width = test_frame.shape[:2]
        
        print("EchoStride running. Press 'q' to quit, 'c' to toggle correction visualization.")
        
        # Settings
        show_corrections = True
        processing_interval = 2  # Process every N frames for better performance
        frame_count = 0
        last_fps_time = time.time()
        fps_count = 0
        fps = 0
        detections = []  # Initialize detections list
        
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break
            
            frame_count += 1
            fps_count += 1
            
            # Process only every Nth frame for performance
            process_this_frame = (frame_count % processing_interval == 0)
            
            # Object detection
            if process_this_frame:
                detections = self.detect_objects(frame)
                
                # Sort by confidence score
                detections.sort(key=lambda x: x['score'], reverse=True)
                
                # Generate audio guidance
                if detections:
                    self.generate_audio_guidance(detections, frame_width, frame_height)
            
            # Calculate FPS
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                fps = fps_count / (current_time - last_fps_time)
                fps_count = 0
                last_fps_time = current_time
            
            # Visualization
            if process_this_frame or not hasattr(self, 'last_display_frame'):
                self.last_display_frame = self.visualize_detections(frame, detections, show_corrections)
                
                # Add FPS and processing info
                cv2.putText(self.last_display_frame, f"FPS: {fps:.1f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                status_text = "CORRECTION: ON" if show_corrections else "CORRECTION: OFF"
                cv2.putText(self.last_display_frame, status_text, (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow('EchoStride: Intelligent Object Detection', self.last_display_frame)
            
            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                show_corrections = not show_corrections
                print(f"Correction visualization: {'ON' if show_corrections else 'OFF'}")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Remove temporary audio directory
        try:
            for file in os.listdir('temp_audio'):
                os.remove(os.path.join('temp_audio', file))
            os.rmdir('temp_audio')
        except:
            pass

if __name__ == "__main__":
    echo_stride = EchoStride()
    echo_stride.run()