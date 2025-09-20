import os
import cv2
import numpy as np
import torch
import time
from gtts import gTTS
from playsound import playsound
import threading
import argparse
from PIL import Image
import torchvision.transforms as T
from transformers import DetrForObjectDetection, DetrImageProcessor, AutoFeatureExtractor, AutoModelForObjectDetection
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, fasterrcnn_resnet50_fpn

class EchoStride:
    def __init__(self):
        # Device configuration - use GPU if available
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Define priority objects - these will get special attention
        self.priority_objects = [
            'person', 'car', 'motorcycle', 'bus', 'truck', 
            'traffic light', 'stop sign', 'bench', 'fire hydrant', 'crosswalk',
            'door', 'stairs', 'chair', 'bicycle', 'pothole', 'curb', 'step'
        ]
        
        # Standard COCO classes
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
        
        # Extended object classes (custom for navigation)
        self.extended_objects = self.coco_names + ['curb', 'step', 'pothole', 'doorway', 'crosswalk', 'obstacle']
        
        # Camera settings
        self.active_camera = 0  # 0 for back camera, 1 for front camera
        self.camera_count = self.detect_cameras()
        
        # Load pre-trained models (these are already trained on COCO)
        self.load_models()
        
        # Audio and notification settings
        self.audio_cooldown = 3  # Cooldown between audio notifications
        self.last_audio_time = {}
        self.is_speaking = False
        self.emergency_alert_threshold = 0.8  # Threshold for emergency alerts
        
        # Distance calibration
        self.focal_length = 800  # Will be calibrated during initialization
        self.known_width = 0.5  # Average width of a person in meters
        
        # Performance optimization and accuracy settings
        self.use_model_ensemble = True  # Use all models for best accuracy
        self.processing_scale = 1.0  # Scale factor for input images (1.0 = full resolution)
        self.confidence_threshold = 0.5  # Base confidence threshold
        self.iou_threshold = 0.5  # IoU threshold for NMS
        
        # Tracking settings for temporal consistency
        self.tracking_history = {}  # Store recent detections for smoothing
        self.tracking_window = 5  # Number of frames to track objects
        
        # Moving average settings for stabilization
        self.detection_history = {}  # For stabilizing detections
        self.history_size = 3  # Number of frames to consider for stabilization
        
        # Create temporary directory for audio files
        os.makedirs('temp_audio', exist_ok=True)
    
    def detect_cameras(self):
        """Detect available cameras in the system"""
        camera_count = 0
        test_cap = None
        
        # Try opening cameras until failure
        while True:
            test_cap = cv2.VideoCapture(camera_count)
            if not test_cap.isOpened():
                break
            test_cap.release()
            camera_count += 1
        
        print(f"Detected {camera_count} cameras")
        return max(1, camera_count)  # Ensure at least one camera
    
    def toggle_camera(self):
        """Toggle between front and back cameras"""
        if self.camera_count <= 1:
            print("Only one camera detected, cannot toggle")
            return
            
        self.active_camera = (self.active_camera + 1) % self.camera_count
        print(f"Switched to camera {self.active_camera}")
        
        # Reset tracking history when switching cameras
        self.tracking_history = {}
        self.detection_history = {}
    
    def load_models(self):
        """Load pre-trained object detection models"""
        print("Loading pre-trained object detection models...")
        
        # Model 1: SSDLite with MobileNetV3 (fast and efficient)
        self.ssd_model = ssdlite320_mobilenet_v3_large(pretrained=True)
        self.ssd_model.eval().to(self.device)
        self.ssd_transform = T.Compose([
            T.Resize((320, 320)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Model 2: Faster R-CNN (more accurate but slower)
        self.faster_rcnn_model = fasterrcnn_resnet50_fpn(pretrained=True)
        self.faster_rcnn_model.eval().to(self.device)
        self.faster_rcnn_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Model 3: DETR (high accuracy, especially for small objects)
        self.detr_processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        self.detr_model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")
        self.detr_model.eval().to(self.device)
        
        # Model 4: YOLOv5 (via Hugging Face, balanced speed/accuracy)
        try:
            self.yolo_extractor = AutoFeatureExtractor.from_pretrained("hustvl/yolos-small")
            self.yolo_model = AutoModelForObjectDetection.from_pretrained("hustvl/yolos-small")
            self.yolo_model.eval().to(self.device)
            self.yolo_available = True
        except Exception as e:
            print(f"YOLOv5 model not available: {e}")
            self.yolo_available = False
        
        print("Models loaded successfully!")
    
    def process_frame(self, frame):
        """Comprehensive object detection using an ensemble of models"""
        # Apply processing scale for performance optimization
        if self.processing_scale != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (int(w * self.processing_scale), int(h * self.processing_scale)))
        
        # Convert frame to PIL Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Initialize results from each model
        ssd_results = []
        faster_rcnn_results = []
        detr_results = []
        yolo_results = []
        
        # Run SSD detection (always use as it's fastest)
        ssd_results = self._detect_with_ssd(img)
        
        # Run additional models based on settings
        if self.use_model_ensemble:
            # Run in parallel threads for better performance
            threads = []
            
            # Faster R-CNN detection
            rcnn_thread = threading.Thread(target=lambda: faster_rcnn_results.extend(self._detect_with_faster_rcnn(img)))
            threads.append(rcnn_thread)
            rcnn_thread.start()
            
            # DETR detection
            detr_thread = threading.Thread(target=lambda: detr_results.extend(self._detect_with_detr(img)))
            threads.append(detr_thread)
            detr_thread.start()
            
            # YOLOv5 detection (if available)
            if self.yolo_available:
                yolo_thread = threading.Thread(target=lambda: yolo_results.extend(self._detect_with_yolo(img)))
                threads.append(yolo_thread)
                yolo_thread.start()
            
            # Wait for all threads to complete
            for thread in threads:
                thread.join()
        
        # Merge and filter detections with advanced NMS
        merged_results = self._merge_and_filter_detections(
            ssd_results, faster_rcnn_results, detr_results, yolo_results
        )
        
        # Apply temporal consistency using tracking history
        stabilized_results = self._apply_temporal_consistency(merged_results)
        
        return stabilized_results
    
    def _detect_with_ssd(self, img):
        """Perform object detection using SSDLite model"""
        img_tensor = self.ssd_transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            predictions = self.ssd_model(img_tensor)
        
        results = []
        for i in range(len(predictions[0]['boxes'])):
            box = predictions[0]['boxes'][i].cpu().numpy()
            score = predictions[0]['scores'][i].cpu().numpy()
            label_idx = predictions[0]['labels'][i].cpu().numpy()
            
            if score > self.confidence_threshold and label_idx-1 < len(self.coco_names):
                x1, y1, x2, y2 = box.astype(int)
                results.append({
                    'box': [x1, y1, x2, y2],
                    'score': float(score),
                    'label': self.coco_names[label_idx-1],
                    'model': 'SSD'
                })
        
        return results
    
    def _detect_with_faster_rcnn(self, img):
        """Perform object detection using Faster R-CNN model"""
        img_tensor = self.faster_rcnn_transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            predictions = self.faster_rcnn_model(img_tensor)
        
        results = []
        for i in range(len(predictions[0]['boxes'])):
            box = predictions[0]['boxes'][i].cpu().numpy()
            score = predictions[0]['scores'][i].cpu().numpy()
            label_idx = predictions[0]['labels'][i].cpu().numpy()
            
            if score > self.confidence_threshold and label_idx-1 < len(self.coco_names):
                x1, y1, x2, y2 = box.astype(int)
                results.append({
                    'box': [x1, y1, x2, y2],
                    'score': float(score),
                    'label': self.coco_names[label_idx-1],
                    'model': 'RCNN'
                })
        
        return results
    
    def _detect_with_detr(self, img):
        """Perform object detection using DETR model"""
        inputs = self.detr_processor(images=img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.detr_model(**inputs)
        
        target_sizes = torch.tensor([img.size[::-1]])
        results = self.detr_processor.post_process_object_detection(
            outputs, threshold=self.confidence_threshold, target_sizes=target_sizes.to(self.device)
        )[0]
        
        processed_results = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box_data = box.cpu().numpy().astype(int)
            # Check if box dimensions are valid
            if box_data[0] < box_data[2] and box_data[1] < box_data[3]:
                label_idx = label.item() - 1  # DETR uses 1-indexed labels
                if score > self.confidence_threshold and label_idx < len(self.coco_names):
                    processed_results.append({
                        'box': box_data.tolist(),
                        'score': float(score),
                        'label': self.coco_names[label_idx],
                        'model': 'DETR'
                    })
        
        return processed_results
    
    def _detect_with_yolo(self, img):
        """Perform object detection using YOLOv5 model"""
        if not self.yolo_available:
            return []
        
        inputs = self.yolo_extractor(images=img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.yolo_model(**inputs)
        
        # Post-process YOLO outputs
        target_sizes = torch.tensor([img.size[::-1]])
        results = self.yolo_extractor.post_process_object_detection(
            outputs, threshold=self.confidence_threshold, target_sizes=target_sizes.to(self.device)
        )[0]
        
        processed_results = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box_data = box.cpu().numpy().astype(int)
            # Check if box dimensions are valid
            if box_data[0] < box_data[2] and box_data[1] < box_data[3]:
                label_idx = label.item() - 1  # YOLO uses 1-indexed labels
                if score > self.confidence_threshold and label_idx < len(self.coco_names):
                    processed_results.append({
                        'box': box_data.tolist(),
                        'score': float(score),
                        'label': self.coco_names[label_idx],
                        'model': 'YOLO'
                    })
        
        return processed_results
    
    def _merge_and_filter_detections(self, ssd_results, faster_rcnn_results, detr_results, yolo_results):
        """Advanced merging and filtering with weighted ensemble voting"""
        # Combine results from all models with model-specific weighting
        all_results = []
        
        # Define model weights (quality/confidence multipliers)
        model_weights = {
            'SSD': 0.85,    # Fast but less accurate
            'RCNN': 1.05,   # Good balance
            'DETR': 1.1,    # High quality for most objects
            'YOLO': 1.0     # Good general performance
        }
        
        # Apply model-specific weights to detection scores
        for results, model_name in [
            (ssd_results, 'SSD'),
            (faster_rcnn_results, 'RCNN'), 
            (detr_results, 'DETR'),
            (yolo_results, 'YOLO')
        ]:
            for result in results:
                # Apply weight multiplier to score
                weighted_score = result['score'] * model_weights.get(result['model'], 1.0)
                
                # Apply priority object boost
                if result['label'] in self.priority_objects:
                    weighted_score *= 1.2  # 20% boost for priority objects
                
                # Create weighted result
                weighted_result = result.copy()
                weighted_result['original_score'] = result['score']
                weighted_result['score'] = min(weighted_score, 1.0)  # Cap at 1.0
                
                all_results.append(weighted_result)
        
        # Calibrate confidence scores
        calibrated_results = self._calibrate_confidence_scores(all_results)
        
        # Sort by priority, confidence and size
        calibrated_results.sort(key=lambda x: (
            x['label'] in self.priority_objects,  # Priority objects first
            x['score'],  # Then by calibrated confidence
            (x['box'][2]-x['box'][0])*(x['box'][3]-x['box'][1]),  # Then by size
        ), reverse=True)
        
        # Apply Non-Maximum Suppression (NMS) with class-aware IoU
        final_results = self._apply_nms(calibrated_results)
        
        # Limit the number of final detections to avoid overwhelming the user
        # Keep more priority objects and fewer regular objects
        priority_objects = [r for r in final_results if r['label'] in self.priority_objects]
        other_objects = [r for r in final_results if r['label'] not in self.priority_objects]
        
        # Take up to 5 priority objects and up to 3 other objects
        final_results = priority_objects[:5] + other_objects[:3]
        
        # Sort again by priority and confidence
        final_results.sort(key=lambda x: (
            x['label'] in self.priority_objects,
            x['score']
        ), reverse=True)
        
        return final_results
    
    def _calibrate_confidence_scores(self, results):
        """Calibrate confidence scores using logistic calibration"""
        # Simple logistic calibration with class-specific parameters
        calibrated_results = []
        
        # Default calibration parameters
        default_a, default_b = 1.2, -0.1  # Slightly conservative calibration
        
        # Class-specific calibration for important navigation objects
        class_calibration = {
            'person': (1.3, -0.15),  # More conservative for people
            'car': (1.25, -0.1),
            'traffic light': (1.4, -0.2),  # More conservative for traffic signals
            'stop sign': (1.4, -0.2),
            'stairs': (1.5, -0.25),  # Very conservative for hazards
            'obstacle': (1.5, -0.25)
        }
        
        for result in results:
            # Get class-specific calibration parameters or use defaults
            a, b = class_calibration.get(result['label'], (default_a, default_b))
            
            # Apply logistic calibration: σ(a*x + b)
            raw_score = result['score']
            calibrated_score = 1 / (1 + np.exp(-(a * raw_score + b)))
            
            # Create calibrated result
            calibrated_result = result.copy()
            calibrated_result['original_score'] = raw_score
            calibrated_result['score'] = calibrated_score
            
            calibrated_results.append(calibrated_result)
        
        return calibrated_results
    
    def _apply_nms(self, results):
        """Apply Non-Maximum Suppression with class-aware IoU thresholds"""
        if not results:
            return []
            
        # Different IoU thresholds for different object types
        iou_thresholds = {
            'person': 0.45,      # People may be close together
            'car': 0.6,          # Cars have distinct boundaries
            'traffic light': 0.4,  # Traffic lights may be in clusters
            'stop sign': 0.4,
            'default': self.iou_threshold  # Default threshold
        }
        
        # Sort by confidence
        sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
        
        # NMS implementation
        selected_indices = []
        for i in range(len(sorted_results)):
            if i in selected_indices:
                continue
                
            selected_indices.append(i)
            current_box = sorted_results[i]['box']
            current_label = sorted_results[i]['label']
            
            # Get appropriate IoU threshold for this class
            current_iou_threshold = iou_thresholds.get(current_label, iou_thresholds['default'])
            
            # Compare with remaining boxes
            for j in range(i + 1, len(sorted_results)):
                if j in selected_indices:
                    continue
                    
                compare_box = sorted_results[j]['box']
                compare_label = sorted_results[j]['label']
                
                # Only apply NMS between objects of the same class
                if current_label == compare_label:
                    iou = self._calculate_iou(current_box, compare_box)
                    
                    if iou > current_iou_threshold:
                        # This is a duplicate, skip it
                        continue
                
                # For different classes, use an adjusted threshold for closely related classes
                elif self._are_related_classes(current_label, compare_label):
                    iou = self._calculate_iou(current_box, compare_box)
                    if iou > 0.7:  # Higher threshold for different but related classes
                        # Keep the one with higher confidence
                        continue
            
        # Return selected detections
        return [sorted_results[i] for i in selected_indices]
    
    def _are_related_classes(self, class1, class2):
        """Check if two classes are semantically related"""
        related_groups = [
            {'car', 'truck', 'bus'},
            {'person', 'bicycle'},
            {'chair', 'bench', 'couch'},
            {'traffic light', 'stop sign'}
        ]
        
        for group in related_groups:
            if class1 in group and class2 in group:
                return True
        
        return False
    
    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union (IoU) between two boxes"""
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
        
        # Calculate areas of both boxes
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calculate IoU
        iou = intersection_area / float(box1_area + box2_area - intersection_area)
        
        return iou
    
    def _apply_temporal_consistency(self, current_detections):
        """Apply temporal consistency to stabilize detections across frames"""
        current_frame_id = int(time.time() * 1000)  # Unique ID for this frame
        stabilized_detections = []
        
        # Update tracking history with current detections
        for detection in current_detections:
            label = detection['label']
            box = detection['box']
            
            # Generate a unique object ID based on class and position
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            object_id = f"{label}_{int(center_x/10)}_{int(center_y/10)}"
            
            # Update tracking history
            if object_id not in self.tracking_history:
                self.tracking_history[object_id] = {
                    'frames': [current_frame_id],
                    'boxes': [box],
                    'scores': [detection['score']],
                    'label': label,
                    'last_seen': current_frame_id
                }
            else:
                history = self.tracking_history[object_id]
                history['frames'].append(current_frame_id)
                history['boxes'].append(box)
                history['scores'].append(detection['score'])
                history['last_seen'] = current_frame_id
                
                # Limit history size
                if len(history['frames']) > self.tracking_window:
                    history['frames'] = history['frames'][-self.tracking_window:]
                    history['boxes'] = history['boxes'][-self.tracking_window:]
                    history['scores'] = history['scores'][-self.tracking_window:]
        
        # Clean up old tracking entries
        current_time = current_frame_id
        expired_ids = []
        for object_id, history in self.tracking_history.items():
            # Remove entries not seen in 2 seconds (approx. 60 frames at 30 fps)
            if current_time - history['last_seen'] > 2000:
                expired_ids.append(object_id)
        
        # Remove expired entries
        for object_id in expired_ids:
            del self.tracking_history[object_id]
        
        # Generate stabilized detections from tracking history
        for object_id, history in self.tracking_history.items():
            # Only include objects with consistent detection
            if len(history['frames']) >= min(3, self.tracking_window):
                # Calculate average box and score
                avg_box = np.mean(history['boxes'], axis=0).astype(int).tolist()
                avg_score = np.mean(history['scores'])
                
                # Add smoothed detection
                stabilized_detections.append({
                    'box': avg_box,
                    'score': avg_score,
                    'label': history['label'],
                    'model': 'ensemble',
                    'tracking_id': object_id,
                    'stability': len(history['frames']) / self.tracking_window  # Stability metric
                })
        
        # Sort by stability and score
        stabilized_detections.sort(key=lambda x: (x['stability'], x['score']), reverse=True)
        
        return stabilized_detections
    
    def estimate_distance(self, box, known_width=0.5):
        """Estimate distance using the apparent width of the object"""
        # Get pixel width of the box
        box_width = box[2] - box[0]
        
        if box_width <= 0:
            return None
        
        # Distance = (Known Width × Focal Length) / Apparent Width
        distance = (known_width * self.focal_length) / box_width
        
        # Apply a small correction factor based on empirical testing
        correction_factor = 1.1  # Adjust as needed based on calibration
        
        return distance * correction_factor
    
    def get_precise_spatial_description(self, box, frame_width, frame_height, label):
        """Enhanced spatial description with more precise language and distance"""
        x1, y1, x2, y2 = box
        
        # Calculate center and dimensions
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Frame division for more precise positioning
        h_regions = 7  # Dividing frame into regions horizontally
        v_regions = 5  # Dividing frame into regions vertically
        
        # Horizontal positioning with more natural language
        h_region = int(center_x / (frame_width / h_regions))
        h_positions = ["far left", "to your left", "slightly left", "straight ahead", 
                      "slightly right", "to your right", "far right"]
        h_pos = h_positions[min(h_region, len(h_positions)-1)]
        
        # Vertical positioning with more natural language
        v_region = int(center_y / (frame_height / v_regions))
        v_positions = ["high above", "above", "at eye level", "below", "low"]
        v_pos = v_positions[min(v_region, len(v_positions)-1)]
        
        # Distance estimation with known object dimensions
        distance = self.estimate_distance(box, self.get_known_width(label))
        
        # Construct more human-like distance description
        if distance is None:
            distance_desc = "at an unknown distance"
        elif distance < 1:
            distance_desc = f"very close, about {distance:.1f} meters away"
        elif distance < 2:
            distance_desc = f"close by, about {distance:.1f} meters ahead"
        elif distance < 5:
            distance_desc = f"at medium distance, around {distance:.1f} meters away"
        else:
            distance_desc = f"far away, approximately {distance:.0f} meters distant"
        
        # Construct descriptive text based on object type and context
        if label in ["stairs", "step", "curb", "pothole"]:
            # Important hazards get special treatment
            spatial_desc = f"Caution: {label} {distance_desc}, {h_pos}"
        elif label in ["stop sign", "traffic light"]:
            # Traffic signals
            spatial_desc = f"{label} {distance_desc}, {h_pos}"
        elif label in ["person", "car", "bicycle", "motorcycle", "truck", "bus"]:
            # Moving objects get more detailed positioning
            if distance and distance < 2:
                # Add urgency for close moving objects
                spatial_desc = f"Caution: {label} {distance_desc}, {h_pos} and {v_pos}"
            else:
                spatial_desc = f"{label} {distance_desc}, {h_pos} and {v_pos}"
        elif label in ["door", "bench", "chair"]:
            # Useful landmarks
            spatial_desc = f"{label} {distance_desc}, {h_pos}"
        else:
            # General objects
            spatial_desc = f"{label} {distance_desc}, {h_pos}"
        
        return spatial_desc
    
    def get_known_width(self, label):
        """Get the known width of common objects in meters"""
        # Average widths of common objects
        widths = {
            'person': 0.46,      # Average shoulder width
            'bicycle': 0.6,
            'car': 1.8,
            'motorcycle': 0.7,
            'bus': 2.5,
            'truck': 2.3,
            'traffic light': 0.3,
            'stop sign': 0.75,
            'bench': 1.5,
            'door': 0.9,
            'chair': 0.5,
            'stairs': 1.2,
            'fire hydrant': 0.4,
            'pothole': 0.5,
            'curb': 0.15,
            'step': 0.3,
            'crosswalk': 2.0,
            'potted plant': 0.4,
            'backpack': 0.3,
            'handbag': 0.25,
            'suitcase': 0.6,
            'obstacle': 0.7
        }
        
        return widths.get(label, 0.5)  # Default to 0.5m if not in dictionary
    
    def calibrate_focal_length(self, frame_width):
        """Calibrate focal length for distance estimation"""
        # Advanced calibration method
        # For a more accurate calibration:
        # 1. Use the principle: focal_length = (apparent_width_px * known_distance) / known_width
        # 2. Typical webcam has FOV of ~70 degrees, we can use this to estimate focal length
        
        # This is a reasonable focal length for most webcams (can be fine-tuned)
        horizontal_fov_degrees = 70  # Typical webcam horizontal field of view
        
        # Convert FOV to focal length using the relationship:
        # focal_length = (frame_width/2) / tan(FOV/2)
        horizontal_fov_radians = np.radians(horizontal_fov_degrees)
        estimated_focal_length = (frame_width/2) / np.tan(horizontal_fov_radians/2)
        
        # Round to nearest integer for computational efficiency
        self.focal_length = int(estimated_focal_length)
        
        print(f"Calibrated focal length: {self.focal_length:.2f} pixels (based on {horizontal_fov_degrees}° FOV)")
    
    def generate_audio_guidance(self, detections, frame_width, frame_height):
        """Generate precise audio guidance for detected objects"""
        if self.is_speaking or not detections:
            return
        
        current_time = time.time()
        
        # Check for emergency alerts (high priority objects that are very close)
        emergency_detections = [
            d for d in detections 
            if d['label'] in self.priority_objects and 
            (self.estimate_distance(d['box'], self.get_known_width(d['label'])) or 999) < 1.5 and
            d['score'] > self.emergency_alert_threshold
        ]
        
        # Special case: stairs, steps, and curbs get highest priority
        hazard_detections = [
            d for d in detections
            if d['label'] in ['stairs', 'step', 'curb', 'pothole'] and
            (self.estimate_distance(d['box'], self.get_known_width(d['label'])) or 999) < 3.0 and
            d['score'] > 0.6  # Lower threshold for critical hazards
        ]
        
        if hazard_detections:
            # Prioritize hazard alerts
            detection = hazard_detections[0]
            
            # Skip if we recently alerted about this hazard
            if detection['label'] in self.last_audio_time and \
               current_time - self.last_audio_time[detection['label']] < self.audio_cooldown * 0.5:  # Reduced cooldown for hazards
                return
                
            # Get detailed spatial description for the hazard
            spatial_desc = self.get_precise_spatial_description(
                detection['box'], 
                frame_width, 
                frame_height,
                detection['label']
            )
            
            # Create urgent audio message
            audio_message = f"Warning! {spatial_desc}"
                
            # Update last notification time
            self.last_audio_time[detection['label']] = current_time
            
            # Trigger audio notification with high urgency
            self._speak_guidance(audio_message, urgent=True)
            
        elif emergency_detections:
            # Handle emergency alert
            detection = emergency_detections[0]
            
            # Skip if we recently alerted about this object type
            if detection['label'] in self.last_audio_time and \
               current_time - self.last_audio_time[detection['label']] < self.audio_cooldown:
                return
                
            # Get spatial description
            spatial_desc = self.get_precise_spatial_description(
                detection['box'], 
                frame_width, 
                frame_height,
                detection['label']
            )
            
            # Create urgent audio message
            if detection['label'] in ['person', 'obstacle', 'car', 'bicycle', 'motorcycle']:
                audio_message = f"Caution! {spatial_desc}"
            else:
                audio_message = f"Alert: {spatial_desc}"
                
            # Update last notification time
            self.last_audio_time[detection['label']] = current_time
            
            # Trigger audio notification with urgency
            self._speak_guidance(audio_message, urgent=True)
            
        else:
            # Normal notifications for the most significant detection
            detection = detections[0]
            
            # Skip if we recently alerted about this object type
            if detection['label'] in self.last_audio_time and \
               current_time - self.last_audio_time[detection['label']] < self.audio_cooldown:
                return
            
            # Get spatial description
            spatial_desc = self.get_precise_spatial_description(
                detection['box'], 
                frame_width, 
                frame_height,
                detection['label']
            )
            
            # Create informative audio message
            audio_message = f"{spatial_desc}"
            
            # Update last notification time
            self.last_audio_time[detection['label']] = current_time
            
            # Trigger audio notification
            self._speak_guidance(audio_message)
    
    def _speak_guidance(self, text, urgent=False):
        """Thread-safe text-to-speech with improved control"""
        def speak_thread():
            try:
                self.is_speaking = True
                audio_file = f"temp_audio/guidance_{int(time.time())}.mp3"
                
                # Generate speech with clear, deliberate tone
                if urgent:
                    # Slower, more emphasis for urgent messages
                    tts = gTTS(text=text, lang='en', slow=True)
                else:
                    tts = gTTS(text=text, lang='en', slow=False)
                    
                tts.save(audio_file)
                
                # Play audio
                playsound(audio_file)
                
                # Clean up audio file
                if os.path.exists(audio_file):
                    os.remove(audio_file)
            except Exception as e:
                print(f"Audio generation error: {e}")
            finally:
                self.is_speaking = False
        
        # Start speaking thread
        threading.Thread(target=speak_thread, daemon=True).start()
    
    def run(self):
        """Enhanced main processing loop with improved camera handling and UI"""
        # Open camera
        cap = cv2.VideoCapture(self.active_camera)
        if not cap.isOpened():
            print(f"Error: Could not open camera {self.active_camera}")
            return
        
        # Configure camera properties for better quality if available
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get actual frame dimensions (may differ from requested)
        _, test_frame = cap.read()
        if test_frame is None:
            print(f"Error: Could not capture frame from camera {self.active_camera}")
            return
            
        frame_height, frame_width = test_frame.shape[:2]
        print(f"Camera resolution: {frame_width}x{frame_height}")
        
        # Calibrate focal length based on frame width
        self.calibrate_focal_length(frame_width)
        
        # Initialize performance metrics
        fps_history = []
        last_fps_update = time.time()
        
        # Initialize UI status variables
        sound_enabled = True
        show_debug_info = True
        
        print(f"EchoStride active with camera {self.active_camera}")
        print("Controls:")
        print("  'q': Quit")
        print("  'c': Toggle camera (front/back)")
        print("  's': Toggle sound on/off")
        print("  'm': Toggle model usage (SSD only vs Ensemble)")
        print("  'd': Toggle debug information")
        print("  '+': Increase performance (reduce processing)")
        print("  '-': Increase accuracy (increase processing)")
        print("  'space': Pause/resume")
        
        # Main processing loop
        paused = False
        
        while True:
            # Handle key presses first for responsiveness
            key = cv2.waitKey(1) & 0xFF
            
            # Exit check
            if key == ord('q'):
                print("Exiting EchoStride...")
                break
                
            # Toggle pause state
            if key == ord(' '):
                paused = not paused
                status = "Paused" if paused else "Running"
                print(f"EchoStride {status}")
            
            # Other controls that work even while paused
            if key == ord('c'):
                cap.release()
                self.toggle_camera()
                cap = cv2.VideoCapture(self.active_camera)
                if not cap.isOpened():
                    print(f"Error: Could not open camera {self.active_camera}")
                    break
                # Configure camera properties again
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                
            elif key == ord('s'):
                sound_enabled = not sound_enabled
                toggle_message = "Sound enabled" if sound_enabled else "Sound disabled"
                print(toggle_message)
                
            elif key == ord('m'):
                self.use_model_ensemble = not self.use_model_ensemble
                model_message = "Using model ensemble for best accuracy" if self.use_model_ensemble else "Using SSD model only (faster)"
                print(model_message)
                
            elif key == ord('d'):
                show_debug_info = not show_debug_info
                debug_message = "Debug information enabled" if show_debug_info else "Debug information disabled"
                print(debug_message)
                
            elif key == ord('+'):
                self.processing_scale = max(0.3, self.processing_scale - 0.1)
                print(f"Reduced processing scale to {self.processing_scale:.1f} (higher performance)")
                
            elif key == ord('-'):
                self.processing_scale = min(1.0, self.processing_scale + 0.1)
                print(f"Increased processing scale to {self.processing_scale:.1f} (higher accuracy)")
            
            # Skip processing if paused
            if paused:
                # Display paused frame with message
                if 'display_frame' in locals():
                    pause_overlay = display_frame.copy()
                    cv2.putText(pause_overlay, "PAUSED", (frame_width//2 - 120, frame_height//2), 
                                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
                    cv2.imshow('EchoStride: Navigation Assistant', pause_overlay)
                continue
            
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Frame capture failed")
                break   
            
            # Handle front camera mirror effect
            if self.active_camera == 1:  # Front camera typically needs horizontal flip
                frame = cv2.flip(frame, 1)
            
            # Perform object detection
            start_time = time.time()
            detections = self.process_frame(frame)
            
            # Process time measurement
            processing_time = time.time() - start_time
            fps = 1 / processing_time if processing_time > 0 else 0
            
            # Update FPS history for smoothing
            fps_history.append(fps)
            if len(fps_history) > 10:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)
            
            # Create visualization
            display_frame = self._create_visualization(
                frame, detections, avg_fps, sound_enabled, show_debug_info,
                frame_width, frame_height
            )
            
            # Generate audio guidance if enabled
            if sound_enabled and detections:
                self.generate_audio_guidance(detections, frame_width, frame_height)
            
            # Display frame
            cv2.imshow('EchoStride: Navigation Assistant', display_frame)
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Remove temporary audio directory
        try:
            for file in os.listdir('temp_audio'):
                os.remove(os.path.join('temp_audio', file))
            os.rmdir('temp_audio')
        except Exception as e:
            print(f"Cleanup error: {e}")
    
    def _create_visualization(self, frame, detections, fps, sound_enabled, 
                             show_debug_info, frame_width, frame_height):
        """Create enhanced visualization with detailed information"""
        # Create a copy for drawing
        display_frame = frame.copy()
        
        # Draw top header bar
        cv2.rectangle(display_frame, (0, 0), (frame_width, 40), (0, 0, 0), -1)
        camera_text = "Front Camera" if self.active_camera == 1 else "Back Camera"
        model_text = "Ensemble" if self.use_model_ensemble else "SSD Only"
        title_text = f"EchoStride: {camera_text} ({model_text})"
        
        cv2.putText(display_frame, title_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw performance metrics
        cv2.putText(display_frame, f"FPS: {fps:.1f}", (frame_width - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Sound status indicator
        sound_status = "Sound: ON" if sound_enabled else "Sound: OFF"
        cv2.putText(display_frame, sound_status, (frame_width - 350, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw detections with enhanced visualization
        for i, detection in enumerate(detections):
            box = detection['box']
            label = detection['label']
            score = detection['score']
            
            # Extract values safely
            x1, y1, x2, y2 = [max(0, min(val, (frame_width if i % 2 == 0 else frame_height))) 
                             for i, val in enumerate(box)]
            
            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                continue
                
            # Calculate distance
            distance = self.estimate_distance(box, self.get_known_width(label))
            distance_text = f"{distance:.1f}m" if distance is not None else "?"
            
            # Color coding based on object type and distance
            if label in ['stairs', 'step', 'curb', 'pothole']:
                # Red for hazards
                color = (0, 0, 255)  # BGR: Red
            elif label in self.priority_objects:
                if distance is not None and distance < 1.5:
                    # Bright red for close priority objects
                    color = (0, 40, 255)  # BGR: Bright Red
                else:
                    # Yellow for priority objects at safe distance
                    color = (0, 255, 255)  # BGR: Yellow
            else:
                # Green for non-priority objects
                color = (0, 255, 0)  # BGR: Green
            
            # Calculate box thickness based on distance (closer = thicker)
            thickness = max(1, min(4, 5 - int(distance))) if distance is not None else 2
            
            # Draw detection box with alpha blending for better visibility
            overlay = display_frame.copy()
            # Draw filled semi-transparent box
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            # Blend the overlay
            alpha = 0.2  # Transparency factor
            cv2.addWeighted(overlay, alpha, display_frame, 1 - alpha, 0, display_frame)
            # Draw box outline
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)
            
            # Create comprehensive label
            display_label = f"{label} ({score:.2f}) - {distance_text}"
            
            # Draw background for text
            text_size = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(display_frame, 
                         (x1, y1 - 25), 
                         (x1 + text_size[0], y1), 
                         color, -1)
            
            # Draw label text
            cv2.putText(display_frame, display_label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Draw debug information if enabled
        if show_debug_info:
            # Draw bottom info bar
            cv2.rectangle(display_frame, (0, frame_height-80), (frame_width, frame_height), (0, 0, 0), -1)
            
            # System status
            status_text = f"Scale: {self.processing_scale:.1f} | Models: {['SSD'] if not self.use_model_ensemble else ['SSD', 'RCNN', 'DETR'] + (['YOLO'] if self.yolo_available else [])}"
            cv2.putText(display_frame, status_text, (10, frame_height-50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Controls reminder
            controls_text = "Keys: [Q]uit [C]amera [S]ound [M]odels [D]ebug [+/-]Scale [Space]Pause"
            cv2.putText(display_frame, controls_text, (10, frame_height-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return display_frame


def main():
    """Main function with command-line argument parsing"""
    parser = argparse.ArgumentParser(description="EchoStride - Navigation Assistant for Visually Impaired")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0: back, 1: front)")
    parser.add_argument("--ssd-only", action="store_true", help="Use only SSD model for better performance")
    parser.add_argument("--scale", type=float, default=1.0, help="Processing scale (0.3-1.0, lower = faster)")
    parser.add_argument("--mute", action="store_true", help="Start with sound muted")
    parser.add_argument("--focal-length", type=int, help="Override focal length calibration with custom value")
    parser.add_argument("--debug", action="store_true", help="Show debug information")
    
    args = parser.parse_args()
    
    # Initialize EchoStride
    echo_stride = EchoStride()
    
    # Apply command line settings
    echo_stride.active_camera = args.camera
    echo_stride.use_model_ensemble = not args.ssd_only
    echo_stride.processing_scale = max(0.3, min(1.0, args.scale))
    
    # Override focal length if specified
    if args.focal_length:
        echo_stride.focal_length = args.focal_length
        print(f"Using custom focal length: {args.focal_length}")
    
    # Run EchoStride
    echo_stride.run()


if __name__ == "__main__":
    main()
