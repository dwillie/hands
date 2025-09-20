#!/usr/bin/env python3
"""
Real-time 3D hand tracking using MediaPipe and OpenCV.
Provides WebSocket streaming and HTTP API for hand coordinate data.
"""

import asyncio
import json
import threading
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import uvicorn
import websockets
from fastapi import FastAPI


@dataclass
class HandLandmark:
    """3D hand landmark data"""

    x: float
    y: float
    z: float
    z_calibrated: float  # Calibrated Z coordinate (0-1)
    visibility: float


@dataclass
class HandPosition:
    """Hand position at a specific time"""
    x: float
    y: float
    z: float
    timestamp: float


@dataclass
class HandData:
    """Complete hand tracking data"""

    hand_id: int
    handedness: str  # "Left" or "Right"
    landmarks: List[HandLandmark]
    timestamp: float
    hand_scale: float  # Scale of the hand for calibration
    extended_fingers: List[int]  # [thumb, index, middle, ring, pinky] - 1=up, 0=down
    gesture: str  # Detected gesture name
    position: HandPosition  # Current position (wrist)
    velocity: Optional[Tuple[float, float, float]]  # Velocity vector (vx, vy, vz) in pixels/second


class GestureDetector:
    """Base class for gesture detection"""
    
    def __init__(self, name: str):
        self.name = name
    
    def detect(self, extended_fingers: List[int], landmarks: List[HandLandmark]) -> bool:
        """Detect if this gesture is present"""
        raise NotImplementedError


class PatternGesture(GestureDetector):
    """Simple pattern-based gesture using finger extension array"""
    
    def __init__(self, name: str, pattern: List[int]):
        super().__init__(name)
        self.pattern = pattern
    
    def detect(self, extended_fingers: List[int], landmarks: List[HandLandmark]) -> bool:
        return extended_fingers == self.pattern


class PinchGesture(GestureDetector):
    """Pinch gesture based on proximity between thumb and another finger"""
    
    def __init__(self, name: str, finger_index: int, pinch_threshold: float = 0.05):
        super().__init__(name)
        self.finger_index = finger_index  # Index of the finger to pinch with (8=index, 12=middle, etc.)
        self.pinch_threshold = pinch_threshold  # Distance threshold for pinch detection
    
    def detect(self, extended_fingers: List[int], landmarks: List[HandLandmark]) -> bool:
        # Get thumb tip and target finger tip positions
        thumb_tip = landmarks[4]  # Thumb tip
        finger_tip = landmarks[self.finger_index]  # Target finger tip
        
        # Calculate distance between thumb and finger
        distance = np.sqrt((thumb_tip.x - finger_tip.x)**2 + (thumb_tip.y - finger_tip.y)**2)
        
        # Pinch detected if distance is below threshold
        return distance < self.pinch_threshold


class HandTracker:
    """3D hand tracking with MediaPipe"""
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False, max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

        self.current_hands: List[HandData] = []
        self.websocket_clients = set()

        # Z-axis calibration based on hand scale
        self.z_near_scale = None  # Hand scale when closest to camera (max bone length)
        self.z_far_scale = None  # Hand scale when farthest from camera (min bone length)
        self.dynamic_calibration = True  # Enable continuous min/max tracking
        self.min_visibility_threshold = 0.7  # Minimum visibility for reliable measurements

        # Motion tracking history
        self.position_history: Dict[str, List[HandPosition]] = {}  # Key: f"{handedness}_{hand_id}"
        self.history_length = 10  # Keep last 10 positions for velocity calculation
        self.velocity_smoothing = 3  # Use last 3 positions for velocity calculation

        # Gesture smoothing history
        self.gesture_history: Dict[str, List[List[int]]] = {}  # Key: f"{handedness}_{hand_id}", Value: List of finger patterns
        self.gesture_smoothing_frames = 5  # Number of frames to consider for gesture smoothing
        self.gesture_threshold = 0.6  # Fraction of frames where finger must be extended to be considered "up"

        # Gesture detectors
        self.gesture_detectors = [
            # Pattern-based gestures
            PatternGesture("Fist", [0, 0, 0, 0, 0]),
            PatternGesture("Open Palm", [1, 1, 1, 1, 1]),
            PatternGesture("Thumbs Up", [1, 0, 0, 0, 0]),
            PatternGesture("Point", [0, 1, 0, 0, 0]),
            PatternGesture("Peace Sign", [0, 1, 1, 0, 0]),
            PatternGesture("Middle Finger", [0, 0, 1, 0, 0]),
            PatternGesture("Gun", [1, 1, 0, 0, 0]),
            PatternGesture("Three", [0, 1, 1, 1, 0]),
            PatternGesture("Four", [0, 1, 1, 1, 1]),
            PatternGesture("Rock On", [1, 0, 0, 0, 1]),
            PatternGesture("I Love You", [1, 1, 0, 0, 1]),
            
            # Pinch gestures
            PinchGesture("Index Pinch", 8),    # Thumb + Index finger tip (landmark 8)
            PinchGesture("Middle Pinch", 12),  # Thumb + Middle finger tip (landmark 12)
            PinchGesture("Ring Pinch", 16),    # Thumb + Ring finger tip (landmark 16)
            PinchGesture("Pinky Pinch", 20),   # Thumb + Pinky finger tip (landmark 20)
        ]

    def are_all_landmarks_visible(self, landmarks: List[HandLandmark]) -> bool:
        """Check if all hand landmarks are sufficiently visible for reliable measurement"""
        # MediaPipe hand landmarks don't have visibility scores like pose landmarks
        # For hands, if landmarks are detected, they're generally reliable
        # We could add additional checks here if needed (e.g., landmark positions within frame bounds)
        return True

    def calculate_hand_scale(self, landmarks: List[HandLandmark]) -> float:
        """Calculate hand scale based on cumulative bone lengths"""
        # MediaPipe hand detection is generally reliable when landmarks are detected

        # MediaPipe hand landmark indices for finger chains
        finger_chains = [
            [0, 1, 2, 3, 4],  # Thumb: wrist → thumb_cmc → thumb_mcp → thumb_ip → thumb_tip
            [0, 5, 6, 7, 8],  # Index: wrist → index_mcp → index_pip → index_dip → index_tip
            [0, 9, 10, 11, 12],  # Middle: wrist → middle_mcp → middle_pip → middle_dip → middle_tip
            [0, 13, 14, 15, 16],  # Ring: wrist → ring_mcp → ring_pip → ring_dip → ring_tip
            [0, 17, 18, 19, 20],  # Pinky: wrist → pinky_mcp → pinky_pip → pinky_dip → pinky_tip
        ]

        total_bone_length = 0.0

        for chain in finger_chains:
            # Calculate cumulative length along this finger chain
            for i in range(len(chain) - 1):
                point1 = landmarks[chain[i]]
                point2 = landmarks[chain[i + 1]]

                # Calculate 2D Euclidean distance between consecutive joints
                distance = np.sqrt((point1.x - point2.x) ** 2 + (point1.y - point2.y) ** 2)
                total_bone_length += distance

        return total_bone_length

    def detect_gesture(self, extended_fingers: List[int], landmarks: List[HandLandmark]) -> str:
        """Detect hand gesture using class-based gesture detectors"""
        # Check all gesture detectors in order
        for detector in self.gesture_detectors:
            if detector.detect(extended_fingers, landmarks):
                return detector.name

        return "Unknown"

    def get_fingers_up(
        self, landmarks: List[HandLandmark], tips: List[int], pips: List[int], mcps: List[int], handedness: str
    ) -> List[int]:
        """Determine which fingers are extended (up)"""
        fingers = []

        # Thumb (special case - use distance-based detection)
        # Check if thumb is extended by comparing distances between joints
        # This works regardless of hand rotation/orientation
        thumb_is_extended = self.is_thumb_extended(landmarks)
        fingers.append(1 if thumb_is_extended else 0)

        # Other fingers (check if tip is above PIP joint)
        for i in range(1, 5):
            if landmarks[tips[i]].y < landmarks[pips[i]].y:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def is_thumb_extended(self, landmarks: List[HandLandmark]) -> bool:
        """
        Determine if thumb is extended using a simpler, more reliable approach.
        Compare the distance from thumb base to tip vs the thumb when folded.
        """
        # Thumb landmarks: 1=thumb_cmc, 2=thumb_mcp, 3=thumb_ip, 4=thumb_tip
        thumb_cmc = landmarks[1]  # Base of thumb (connects to wrist)
        thumb_mcp = landmarks[2]  # First joint
        thumb_ip = landmarks[3]   # Second joint  
        thumb_tip = landmarks[4]  # Tip of thumb
        
        # Method: Compare direct distance vs folded distance
        # When extended: tip is far from base
        # When folded: tip is close to base (folded against palm)
        
        # Direct distance from base to tip
        base_to_tip = self.calculate_distance(thumb_cmc, thumb_tip)
        
        # Expected distance when folded (approximately distance from base to first joint)
        base_to_mcp = self.calculate_distance(thumb_cmc, thumb_mcp)
        
        # Also check if thumb tip is far from the middle finger MCP (landmark 9)
        # When thumb is folded, it's usually close to other fingers
        # When extended, it's farther away
        middle_mcp = landmarks[9]  # Middle finger base
        tip_to_middle = self.calculate_distance(thumb_tip, middle_mcp)
        
        # Thumb is extended if:
        # 1. Tip is significantly farther from base than when folded
        # 2. Tip is reasonably far from other fingers
        extension_threshold = 1.8  # Tip should be 1.8x farther than base joint
        separation_threshold = 0.08  # Tip should be reasonably separated from other fingers
        
        is_far_from_base = base_to_tip > (base_to_mcp * extension_threshold)
        is_separated = tip_to_middle > separation_threshold
        
        # Debug output (uncomment to see values)
        # print(f"Thumb - Base to tip: {base_to_tip:.3f}, Base to MCP: {base_to_mcp:.3f}, "
        #       f"Ratio: {base_to_tip/base_to_mcp:.2f}, Tip to middle: {tip_to_middle:.3f}")
        
        return is_far_from_base and is_separated

    def calculate_distance(self, point1: HandLandmark, point2: HandLandmark) -> float:
        """Calculate 2D Euclidean distance between two landmarks"""
        return np.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

    def update_gesture_history(self, hand_key: str, extended_fingers: List[int]):
        """Update gesture history for temporal smoothing"""
        if hand_key not in self.gesture_history:
            self.gesture_history[hand_key] = []

        # Add new finger pattern
        self.gesture_history[hand_key].append(extended_fingers.copy())

        # Keep only the last N frames
        if len(self.gesture_history[hand_key]) > self.gesture_smoothing_frames:
            self.gesture_history[hand_key] = self.gesture_history[hand_key][-self.gesture_smoothing_frames:]

    def get_smoothed_finger_pattern(self, hand_key: str) -> List[int]:
        """Get temporally smoothed finger extension pattern"""
        if hand_key not in self.gesture_history or not self.gesture_history[hand_key]:
            return [0, 0, 0, 0, 0]  # Default to closed fist

        history = self.gesture_history[hand_key]
        num_frames = len(history)
        
        # Calculate average extension for each finger over the history
        smoothed_pattern = []
        for finger_idx in range(5):  # 5 fingers
            # Count how many frames this finger was extended
            extended_count = sum(1 for frame in history if frame[finger_idx] == 1)
            
            # Finger is considered extended if it was extended in majority of frames
            extended_ratio = extended_count / num_frames
            is_extended = 1 if extended_ratio >= self.gesture_threshold else 0
            smoothed_pattern.append(is_extended)
        
        return smoothed_pattern

    def set_gesture_smoothing(self, frames: int, threshold: float):
        """Configure gesture smoothing parameters"""
        self.gesture_smoothing_frames = max(1, frames)  # At least 1 frame
        self.gesture_threshold = max(0.0, min(1.0, threshold))  # Clamp between 0 and 1
        print(f"Gesture smoothing updated: {frames} frames, {threshold:.1%} threshold")

    def update_position_history(self, hand_key: str, position: HandPosition):
        """Update position history for a specific hand"""
        if hand_key not in self.position_history:
            self.position_history[hand_key] = []

        # Add new position
        self.position_history[hand_key].append(position)

        # Keep only the last N positions
        if len(self.position_history[hand_key]) > self.history_length:
            self.position_history[hand_key] = self.position_history[hand_key][-self.history_length :]

    def calculate_velocity(self, hand_key: str) -> Optional[Tuple[float, float, float]]:
        """Calculate velocity vector from recent positions"""
        if hand_key not in self.position_history:
            return None

        history = self.position_history[hand_key]
        if len(history) < 2:
            return None

        # Use the last few positions for velocity calculation
        recent_positions = history[-min(self.velocity_smoothing, len(history)) :]
        if len(recent_positions) < 2:
            return None

        # Calculate average velocity over the recent positions
        total_vx = total_vy = total_vz = 0.0
        total_time = 0.0

        for i in range(1, len(recent_positions)):
            prev_pos = recent_positions[i - 1]
            curr_pos = recent_positions[i]

            dt = curr_pos.timestamp - prev_pos.timestamp
            if dt <= 0:
                continue

            # Calculate velocity components (pixels/second for x,y; units/second for z)
            vx = (curr_pos.x - prev_pos.x) / dt
            vy = (curr_pos.y - prev_pos.y) / dt
            vz = (curr_pos.z - prev_pos.z) / dt

            total_vx += vx
            total_vy += vy
            total_vz += vz
            total_time += dt

        if total_time <= 0:
            return None

        # Average velocity
        avg_vx = total_vx / (len(recent_positions) - 1)
        avg_vy = total_vy / (len(recent_positions) - 1)
        avg_vz = total_vz / (len(recent_positions) - 1)

        return (avg_vx, avg_vy, avg_vz)

    def draw_velocity_arrow(self, frame: np.ndarray, position: HandPosition, velocity: Tuple[float, float, float]):
        """Draw velocity arrow on the frame"""
        h, w = frame.shape[:2]

        # Convert normalized coordinates to pixel coordinates
        start_x = int(position.x * w)
        start_y = int(position.y * h)

        # Scale velocity for visualization (adjust multiplier as needed)
        velocity_scale = 100  # Adjust this to make arrows more/less prominent
        end_x = int(start_x + velocity[0] * velocity_scale)
        end_y = int(start_y + velocity[1] * velocity_scale)

        # Calculate arrow magnitude for color coding
        magnitude = np.sqrt(velocity[0] ** 2 + velocity[1] ** 2 + velocity[2] ** 2)

        # Color code by speed: slow=green, medium=yellow, fast=red
        if magnitude < 0.5:
            color = (0, 255, 0)  # Green for slow
        elif magnitude < 2.0:
            color = (0, 255, 255)  # Yellow for medium
        else:
            color = (0, 0, 255)  # Red for fast

        # Draw arrow line
        cv2.arrowedLine(frame, (start_x, start_y), (end_x, end_y), color, 3, tipLength=0.3)

        # Draw velocity magnitude text
        speed_text = f"{magnitude:.1f}"
        cv2.putText(
            frame,
            speed_text,
            (start_x + 10, start_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    def normalize_z_coordinate(self, raw_z: float, hand_scale: float) -> float:
        """Convert raw Z coordinate to normalized 0-1 range based on calibration"""
        if self.z_near_scale is None or self.z_far_scale is None:
            return raw_z  # Return raw value if not calibrated

        # Interpolate based on hand scale
        # Larger scale = closer (z=0), smaller scale = farther (z=1)
        if self.z_far_scale >= self.z_near_scale:
            return 0.5  # Avoid division by zero

        normalized = (self.z_near_scale - hand_scale) / (self.z_near_scale - self.z_far_scale)
        return max(0.0, min(1.0, normalized))  # Clamp to 0-1 range

    def update_dynamic_calibration(self, hand_scale: float):
        """Continuously update min/max bone lengths for dynamic Z calibration"""
        if not self.dynamic_calibration:
            return

        # Update near scale (maximum bone length seen = closest to camera)
        if self.z_near_scale is None or hand_scale > self.z_near_scale:
            self.z_near_scale = hand_scale

        # Update far scale (minimum bone length seen = farthest from camera)
        if self.z_far_scale is None or hand_scale < self.z_far_scale:
            self.z_far_scale = hand_scale

    def calibrate_near(self, hands_data: List[HandData]):
        """Manually calibrate near Z distance"""
        if not hands_data:
            print("No hands detected for near calibration")
            return

        # Use the largest hand scale (closest hand) for calibration
        max_scale = max(hand.hand_scale for hand in hands_data)
        self.z_near_scale = max_scale
        print(f"Near Z manually calibrated with scale: {max_scale:.4f}")
        # Disable dynamic calibration when manually calibrating
        self.dynamic_calibration = False
        print("Dynamic calibration disabled. Press 'd' to re-enable.")

    def calibrate_far(self, hands_data: List[HandData]):
        """Manually calibrate far Z distance"""
        if not hands_data:
            print("No hands detected for far calibration")
            return

        # Use the largest hand scale (closest hand) for calibration
        max_scale = max(hand.hand_scale for hand in hands_data)
        self.z_far_scale = max_scale
        print(f"Far Z manually calibrated with scale: {max_scale:.4f}")

        if self.z_near_scale is not None:
            print("Z-axis calibration complete!")
            print(f"Near scale: {self.z_near_scale:.4f}, Far scale: {self.z_far_scale:.4f}")

        # Disable dynamic calibration when manually calibrating
        self.dynamic_calibration = False
        print("Dynamic calibration disabled. Press 'd' to re-enable.")

    def toggle_dynamic_calibration(self):
        """Toggle dynamic calibration on/off"""
        self.dynamic_calibration = not self.dynamic_calibration
        if self.dynamic_calibration:
            print("Dynamic Z calibration enabled - automatically tracking min/max bone lengths")
        else:
            print("Dynamic Z calibration disabled - using manual calibration only")

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[HandData]]:
        """Process a single frame and return basic hand detection data"""
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        hands_data = []
        current_time = time.time()

        if results.multi_hand_landmarks:
            for hand_id, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                # Extract 3D landmarks
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    landmarks.append(
                        HandLandmark(
                            x=landmark.x,
                            y=landmark.y,
                            z=landmark.z,
                            z_calibrated=landmark.z,  # Will be updated in post-processing
                            visibility=landmark.visibility if hasattr(landmark, "visibility") else 1.0,
                        )
                    )

                # Calculate hand scale
                hand_scale = self.calculate_hand_scale(landmarks)

                # Update dynamic calibration with this measurement
                self.update_dynamic_calibration(hand_scale)

                # Update calibrated Z coordinates for all landmarks
                for landmark in landmarks:
                    landmark.z_calibrated = self.normalize_z_coordinate(landmark.z, hand_scale)

                # Create basic hand data (without gesture/velocity - will be added in post-processing)
                hand_data = HandData(
                    hand_id=hand_id,
                    handedness=handedness.classification[0].label,
                    landmarks=landmarks,
                    timestamp=current_time,
                    hand_scale=hand_scale,
                    extended_fingers=[],  # Will be calculated in post-processing
                    gesture="",  # Will be detected in post-processing
                    position=HandPosition(x=0, y=0, z=0, timestamp=current_time),  # Will be set in post-processing
                    velocity=None,  # Will be calculated in post-processing
                )
                hands_data.append(hand_data)

        return frame, hands_data

    def post_process_hands(self, hands_data: List[HandData]) -> List[HandData]:
        """Post-process hand data to add gesture detection and velocity tracking"""
        processed_hands = []

        for hand_data in hands_data:
            # Get finger extension data (raw, current frame)
            finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
            finger_pips = [3, 6, 10, 14, 18]  # PIP joints (middle joints)
            finger_mcps = [2, 5, 9, 13, 17]  # MCP joints (base joints)
            raw_extended_fingers = self.get_fingers_up(
                hand_data.landmarks, finger_tips, finger_pips, finger_mcps, hand_data.handedness
            )

            # Update gesture history with raw finger data
            hand_key = f"{hand_data.handedness}_{hand_data.hand_id}"
            self.update_gesture_history(hand_key, raw_extended_fingers)

            # Get temporally smoothed finger pattern
            smoothed_extended_fingers = self.get_smoothed_finger_pattern(hand_key)

            # Detect gesture based on smoothed finger pattern and landmarks
            gesture = self.detect_gesture(smoothed_extended_fingers, hand_data.landmarks)

            # Create position data (using wrist as reference point)
            wrist = hand_data.landmarks[0]
            position = HandPosition(
                x=wrist.x, y=wrist.y, z=wrist.z_calibrated, timestamp=hand_data.timestamp
            )

            # Update position history and calculate velocity
            hand_key = f"{hand_data.handedness}_{hand_data.hand_id}"
            self.update_position_history(hand_key, position)
            velocity = self.calculate_velocity(hand_key)

            # Update hand data with post-processed information
            processed_hand = HandData(
                hand_id=hand_data.hand_id,
                handedness=hand_data.handedness,
                landmarks=hand_data.landmarks,
                timestamp=hand_data.timestamp,
                hand_scale=hand_data.hand_scale,
                extended_fingers=smoothed_extended_fingers,  # Use smoothed pattern
                gesture=gesture,
                position=position,
                velocity=velocity,
            )
            processed_hands.append(processed_hand)

        return processed_hands

    def render_hands(self, frame: np.ndarray, hands_data: List[HandData]) -> np.ndarray:
        """Render hand tracking visualization on frame"""
        annotated_frame = frame.copy()
        h, w = frame.shape[:2]

        for hand_data in hands_data:
            # Draw hand landmarks manually since we can't easily recreate MediaPipe objects
            color = (0, 255, 255)  # Yellow for all hands
            h, w = annotated_frame.shape[:2]
            
            # Draw landmarks as circles
            for landmark in hand_data.landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(annotated_frame, (x, y), 3, color, -1)
            
            # Draw hand connections manually
            connections = [
                # Thumb
                (0, 1), (1, 2), (2, 3), (3, 4),
                # Index finger  
                (0, 5), (5, 6), (6, 7), (7, 8),
                # Middle finger
                (0, 9), (9, 10), (10, 11), (11, 12),
                # Ring finger
                (0, 13), (13, 14), (14, 15), (15, 16),
                # Pinky
                (0, 17), (17, 18), (18, 19), (19, 20),
                # Palm connections
                (5, 9), (9, 13), (13, 17)
            ]
            
            for connection in connections:
                start_idx, end_idx = connection
                start_landmark = hand_data.landmarks[start_idx]
                end_landmark = hand_data.landmarks[end_idx]
                
                start_x = int(start_landmark.x * w)
                start_y = int(start_landmark.y * h)
                end_x = int(end_landmark.x * w)
                end_y = int(end_landmark.y * h)
                
                cv2.line(annotated_frame, (start_x, start_y), (end_x, end_y), color, 2)

            # Add hand info text and coordinates
            wrist = hand_data.landmarks[0]
            text = f"{hand_data.handedness}"
            coords_text = f"X:{wrist.x:.3f} Y:{wrist.y:.3f} Z:{wrist.z_calibrated:.3f}"
            scale_text = f"Scale:{hand_data.hand_scale:.3f}"
            gesture_text = f"Gesture: {hand_data.gesture}"
            fingers_text = f"Fingers: {hand_data.extended_fingers}"

            # Hand label
            cv2.putText(
                annotated_frame,
                text,
                (int(wrist.x * w), int(wrist.y * h) - 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

            # Gesture display (larger and prominent)
            gesture_color = (0, 255, 0) if hand_data.gesture != "Unknown" else (0, 0, 255)
            cv2.putText(
                annotated_frame,
                gesture_text,
                (int(wrist.x * w), int(wrist.y * h) - 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                gesture_color,
                2,
            )

            # Finger pattern display
            cv2.putText(
                annotated_frame,
                fingers_text,
                (int(wrist.x * w), int(wrist.y * h) - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1,
            )

            # Coordinate display (calibrated Z)
            cv2.putText(
                annotated_frame,
                coords_text,
                (int(wrist.x * w), int(wrist.y * h) - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )

            # Scale display
            cv2.putText(
                annotated_frame,
                scale_text,
                (int(wrist.x * w), int(wrist.y * h) - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

            # Draw velocity arrow if available
            if hand_data.velocity is not None:
                self.draw_velocity_arrow(annotated_frame, hand_data.position, hand_data.velocity)

        # Display calibration status
        self.draw_calibration_status(annotated_frame)

        return annotated_frame

    def draw_calibration_status(self, frame: np.ndarray):
        """Draw calibration status on frame"""
        h, w = frame.shape[:2]

        # Main status line
        if self.z_near_scale is not None and self.z_far_scale is not None:
            status = f"Z-CALIBRATED | Near:{self.z_near_scale:.3f} Far:{self.z_far_scale:.3f}"
            color = (0, 255, 0)  # Green
        elif self.z_near_scale is not None:
            status = "NEAR calibrated | Press 'F' to calibrate FAR distance"
            color = (0, 255, 255)  # Yellow
        elif self.z_far_scale is not None:
            status = "FAR calibrated | Press 'N' to calibrate NEAR distance"
            color = (0, 255, 255)  # Yellow
        else:
            status = "Z-AXIS NOT CALIBRATED | Press 'N' for near, 'F' for far"
            color = (0, 0, 255)  # Red

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Dynamic calibration status line
        if self.dynamic_calibration:
            dynamic_status = "DYNAMIC CALIBRATION: ON (auto-tracking min/max)"
            dynamic_color = (0, 255, 0)  # Green
        else:
            dynamic_status = "DYNAMIC CALIBRATION: OFF (manual only) | Press 'D' to enable"
            dynamic_color = (0, 165, 255)  # Orange

        cv2.putText(frame, dynamic_status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, dynamic_color, 1)

    async def broadcast_to_websockets(self, hands_data: List[HandData]):
        """Broadcast hand data to all connected WebSocket clients"""
        if not self.websocket_clients:
            return

        message = json.dumps({"timestamp": time.time(), "hands": [asdict(hand) for hand in hands_data]})

        # Send to all connected clients
        disconnected = set()
        for client in self.websocket_clients:
            try:
                await client.send(message)
            except websockets.exceptions.ConnectionClosed:
                disconnected.add(client)

        # Remove disconnected clients
        self.websocket_clients -= disconnected


def export_hand_data(hands_data: List[HandData]):
    """Export current hand data to JSON file"""
    if not hands_data:
        print("No hand data to export")
        return

    filename = f"hand_data_{int(time.time())}.json"
    with open(filename, "w") as f:
        json.dump([asdict(hand) for hand in hands_data], f, indent=2)
    print(f"Exported hand data to {filename}")


# FastAPI HTTP API
app = FastAPI(title="Hand Tracking API", version="1.0.0")
tracker_instance: Optional[HandTracker] = None


@app.get("/hands")
async def get_hands():
    """Get current hand tracking data"""
    if tracker_instance and tracker_instance.current_hands:
        return {"timestamp": time.time(), "hands": [asdict(hand) for hand in tracker_instance.current_hands]}
    return {"timestamp": time.time(), "hands": []}


@app.post("/export")
async def export_data():
    """Export current hand data to JSON file"""
    if tracker_instance and tracker_instance.current_hands:
        export_hand_data(tracker_instance.current_hands)
        return {"message": "Hand data exported successfully"}
    return {"error": "No hand data to export"}


# WebSocket handler
async def websocket_handler(websocket, path):
    """Handle WebSocket connections"""
    if tracker_instance:
        tracker_instance.websocket_clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            tracker_instance.websocket_clients.discard(websocket)


async def start_websocket_server():
    """Start WebSocket server"""
    return await websockets.serve(websocket_handler, "localhost", 8765)


def run_http_api():
    """Run FastAPI HTTP server"""
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


def find_best_camera():
    """Find the best available camera with widest field of view"""
    print("Scanning for available cameras...")

    for camera_id in range(5):  # Check first 5 camera indices
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            # Test if camera actually works
            ret, frame = cap.read()
            if ret:
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                print(f"Camera {camera_id}: {width}x{height} - Available")

                # Try to set higher resolution to test camera capabilities
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

                if actual_width >= 1280:
                    print(f"Camera {camera_id}: Supports HD resolution ({actual_width}x{actual_height})")
                    cap.release()
                    return camera_id

            cap.release()
        else:
            print(f"Camera {camera_id}: Not available")

    print("Using default camera 0")
    return 0


def main():
    """Main application entry point"""
    global tracker_instance

    print("Starting Hand Tracking 3D...")
    print("Controls:")
    print("- 'q' to quit")
    print("- 'n' to manually calibrate NEAR Z (hands close to camera)")
    print("- 'f' to manually calibrate FAR Z (hands far from camera)")
    print("- 'd' to toggle dynamic calibration (auto min/max tracking)")
    print("- 'e' to export current hand data")
    print("- WebSocket server: ws://localhost:8765")
    print("- HTTP API: http://localhost:8000")
    print()
    print("Dynamic calibration is ON by default - automatically tracks min/max bone lengths")

    # Initialize tracker
    tracker_instance = HandTracker()

    # Start HTTP API in separate thread
    api_thread = threading.Thread(target=run_http_api, daemon=True)
    api_thread.start()

    # Start WebSocket server
    async def run_tracking():
        websocket_server = await start_websocket_server()

        # Find and initialize the best available camera
        camera_id = find_best_camera()
        cap = cv2.VideoCapture(camera_id)

        # Set resolution (higher resolution can help with hand detection)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Try to set wider field of view if camera supports it
        # Note: Not all cameras support these properties
        try:
            # Set auto exposure for better lighting adaptation
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Enable auto exposure

            # Increase brightness and contrast for better hand detection
            cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.1)
            cap.set(cv2.CAP_PROP_CONTRAST, 0.2)

            # Set focus to infinity for wider effective range
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # Enable autofocus

            # Try to maximize field of view (camera dependent)
            cap.set(cv2.CAP_PROP_ZOOM, 1.0)  # Minimum zoom = maximum FOV

            print("Applied camera optimizations for hand tracking")
        except Exception as e:
            print(f"Some camera settings not supported: {e}")

        # Print actual camera settings
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"Camera initialized: {width}x{height} @ {fps}fps")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read from camera")
                    break

                # Process frame (pure detection)
                processed_frame, raw_hands_data = tracker_instance.process_frame(frame)

                # Post-process hands (gesture detection and velocity calculation)
                hands_data = tracker_instance.post_process_hands(raw_hands_data)

                # Render visualization
                annotated_frame = tracker_instance.render_hands(processed_frame, hands_data)

                # Update current hands for API access
                tracker_instance.current_hands = hands_data

                # Broadcast to WebSocket clients
                if hands_data:
                    await tracker_instance.broadcast_to_websockets(hands_data)

                # Display frame
                cv2.imshow("Hand Tracking 3D", annotated_frame)

                # Handle keyboard input and window events
                key = cv2.waitKey(1) & 0xFF

                # Check if window was closed (with error handling)
                try:
                    if cv2.getWindowProperty("Hand Tracking 3D", cv2.WND_PROP_VISIBLE) < 1:
                        print("Window closed by user (1)")
                        break
                except cv2.error:
                    # Window doesn't exist or was closed, probably they hit the X
                    # and then getWindowProperty threw because there was no window
                    print("Window closed by user (2)")
                    break

                if key == ord("q") or key == 27:  # q or ESC
                    break
                elif key == ord("n"):
                    tracker_instance.calibrate_near(hands_data)
                elif key == ord("f"):
                    tracker_instance.calibrate_far(hands_data)
                elif key == ord("d"):
                    tracker_instance.toggle_dynamic_calibration()
                elif key == ord("e"):
                    export_hand_data(hands_data)

        finally:
            cap.release()
            cv2.destroyAllWindows()
            websocket_server.close()
            await websocket_server.wait_closed()

    # Run the async tracking loop
    asyncio.run(run_tracking())


if __name__ == "__main__":
    main()
