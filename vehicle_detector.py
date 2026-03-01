"""
Vehicle Detection Model using Fine-tuned ResNet50
Detects and counts vehicles from traffic camera feeds
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
from typing import List, Tuple, Dict
import time


class VehicleDetector:
    """Fine-tuned ResNet50 for vehicle detection and classification"""
    
    def __init__(self, num_classes: int = 4, model_path: str = None):
        """
        Initialize the vehicle detector
        
        Args:
            num_classes: Number of vehicle types (car, truck, bus, motorcycle)
            model_path: Path to pretrained model weights
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = num_classes
        
        # Load ResNet50 and fine-tune
        self.model = models.resnet50(pretrained=True)
        
        # Modify final layer for vehicle classification
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        self.model = self.model.to(self.device)
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.class_names = ['car', 'truck', 'bus', 'motorcycle']
        
    def detect_vehicles(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect vehicles in a frame
        
        Args:
            frame: Input image frame (BGR format)
            
        Returns:
            List of detected vehicles with bounding boxes and classes
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Use background subtraction for motion detection
        vehicles = self._get_vehicle_regions(rgb_frame)
        
        detections = []
        for bbox in vehicles:
            x, y, w, h = bbox
            vehicle_img = rgb_frame[y:y+h, x:x+w]
            
            if vehicle_img.size == 0:
                continue
                
            # Classify vehicle type
            vehicle_class, confidence = self._classify_vehicle(vehicle_img)
            
            if confidence > 0.7:  # Confidence threshold
                detections.append({
                    'bbox': bbox,
                    'class': vehicle_class,
                    'confidence': confidence
                })
        
        return detections
    
    def _get_vehicle_regions(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Extract regions that might contain vehicles using computer vision"""
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size
        vehicle_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter by typical vehicle size in frame
            if 2000 < area < 50000 and 0.5 < w/h < 3:
                vehicle_regions.append((x, y, w, h))
        
        return vehicle_regions
    
    def _classify_vehicle(self, vehicle_img: np.ndarray) -> Tuple[str, float]:
        """Classify vehicle type using ResNet50"""
        # Convert to PIL Image
        pil_img = Image.fromarray(vehicle_img)
        
        # Preprocess
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        vehicle_class = self.class_names[predicted.item()]
        conf_score = confidence.item()
        
        return vehicle_class, conf_score
    
    def count_vehicles(self, detections: List[Dict]) -> Dict[str, int]:
        """Count vehicles by type"""
        counts = {class_name: 0 for class_name in self.class_names}
        counts['total'] = len(detections)
        
        for detection in detections:
            vehicle_class = detection['class']
            counts[vehicle_class] += 1
        
        return counts


class TrafficDensityAnalyzer:
    """Analyze traffic density and flow patterns"""
    
    def __init__(self):
        self.history = []
        self.max_history = 100
        
    def analyze_density(self, vehicle_count: int, frame_area: int) -> str:
        """Calculate traffic density level"""
        density = vehicle_count / (frame_area / 1000000)  # vehicles per million pixels
        
        if density < 2:
            return "low"
        elif density < 5:
            return "medium"
        else:
            return "high"
    
    def update_history(self, vehicle_count: int):
        """Track vehicle count over time"""
        self.history.append(vehicle_count)
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def get_average_flow(self) -> float:
        """Calculate average traffic flow"""
        if not self.history:
            return 0.0
        return sum(self.history) / len(self.history)
    
    def detect_congestion(self) -> bool:
        """Detect if there's traffic congestion"""
        if len(self.history) < 10:
            return False
        
        recent_avg = sum(self.history[-10:]) / 10
        overall_avg = self.get_average_flow()
        
        # Congestion if recent traffic is 50% higher than average
        return recent_avg > overall_avg * 1.5


if __name__ == "__main__":
    # Demo
    print("🚗 Vehicle Detection System Initialized")
    print("=" * 50)
    
    detector = VehicleDetector()
    analyzer = TrafficDensityAnalyzer()
    
    # Simulate detection on a test image
    test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    start_time = time.time()
    detections = detector.detect_vehicles(test_frame)
    inference_time = time.time() - start_time
    
    counts = detector.count_vehicles(detections)
    
    print(f"\n📊 Detection Results:")
    print(f"   Total vehicles: {counts['total']}")
    print(f"   Cars: {counts['car']}")
    print(f"   Trucks: {counts['truck']}")
    print(f"   Buses: {counts['bus']}")
    print(f"   Motorcycles: {counts['motorcycle']}")
    print(f"\n⚡ Inference time: {inference_time*1000:.2f}ms")
    
    density = analyzer.analyze_density(counts['total'], test_frame.shape[0] * test_frame.shape[1])
    print(f"🚦 Traffic density: {density}")
