# Hand Tracking 3D

Real-time 3D hand tracking and gesture recognition using Python, MediaPipe, and webcam. Provides accurate finger skeleton data, calibrated depth coordinates, gesture detection, and comprehensive APIs for integration.

- **Real-time '3D' hand detection** using MediaPipe and webcam
- **Multi-hand support** - tracks up to 2 hands simultaneously
- **21 landmark points** per hand with XYZ coordinates
- **Bone length analysis** - gesture-resistant depth calculation
- **Z-axis calibration** based on hand scale (bone lengths)
- **Dynamic calibration** - adapts depth range as you use it
- **Gesture-independent** - accounts for hand pose in depth readings
- **11+ gesture patterns** including fist, peace sign, thumbs up, rock on
- **Real-time detection** with instant visual feedback
- **Finger extension data** - raw [1,0,1,0,1] arrays exposed
- **Pattern-based matching** - simple array comparisons
- **WebSocket streaming** - real-time data push on `ws://localhost:8765`
- **HTTP REST API** - pull data on demand via `http://localhost:8000`
- **JSON export** - save hand data with coordinates and gestures
- **Multi-client support** - broadcast to multiple WebSocket connections

### Installation

```bash
# Create and activate conda environment
conda env create -f environment.yml
conda activate finger-track
python main.py
```

The application will:

1. **Scan for cameras** and select the best available one
2. **Start WebSocket server** on port 8765
3. **Start HTTP API server** on port 8000
4. **Open camera window** with real-time hand tracking

### Keyboard Controls

- **Q/Esc** - Quit the application
- **N** - Manually calibrate NEAR distance (hands close to camera)
- **F** - Manually calibrate FAR distance (hands far from camera)  
- **D** - Toggle dynamic calibration (auto min/max tracking)
- **E** - Export current hand data to JSON file

### Window Controls

- **Click X** - Close window and exit application
- **Dynamic calibration** - ON by default, automatically learns your depth range

### Hand Data Structure

```json
{
  "timestamp": 1234567890.123,
  "hands": [
    {
      "hand_id": 0,
      "handedness": "Right",
      "gesture": "Peace Sign",
      "extended_fingers": [0, 1, 1, 0, 0],
      "hand_scale": 0.234,
      "landmarks": [
        {
          "x": 0.5,
          "y": 0.3, 
          "z": -0.1,
          "z_calibrated": 0.2,
          "visibility": 1.0
        }
      ]
    }
  ]
}
```

### Extended Fingers Array

- **Format**: `[thumb, index, middle, ring, pinky]`
- **Values**: `1` = extended, `0` = folded
- **Example**: `[0, 1, 1, 0, 0]` = Peace Sign (index + middle up)

### Some of the simple gestures

| Gesture | Pattern | Description |
|---------|---------|-------------|
| Fist | `[0, 0, 0, 0, 0]` | All fingers closed |
| Open Palm | `[1, 1, 1, 1, 1]` | All fingers extended |
| Thumbs Up | `[1, 0, 0, 0, 0]` | Only thumb up |
| Point | `[0, 1, 0, 0, 0]` | Index finger pointing |
| Peace Sign | `[0, 1, 1, 0, 0]` | Index + middle up |
| Middle Finger | `[0, 0, 1, 0, 0]` | Middle finger up |
| Gun | `[1, 1, 0, 0, 0]` | Thumb + index up |
| Three | `[0, 1, 1, 1, 0]` | Three fingers up |
| Four | `[0, 1, 1, 1, 1]` | Four fingers up |
| Rock On | `[1, 0, 0, 0, 1]` | Thumb + pinky up 🤙 |
| I Love You | `[1, 1, 0, 0, 1]` | ASL "I Love You" 🤟 |

Also supports more complex gestures based on finger bone proximities with the `PinchGesture` `GestureDetector`s.

### WebSocket API

Connect to `ws://localhost:8765` for real-time hand tracking data.

```javascript
const ws = new WebSocket('ws://localhost:8765');
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log('Hand data:', data.hands);
};
```

### HTTP REST API

#### Get Current Hand Data

```http
GET http://localhost:8000/hands
```

#### Export Hand Data

```http
POST http://localhost:8000/export
```

### Adding Custom Gestures

Add new gestures to the `GESTURE_PATTERNS` dictionary in `main.py`:

```python
GESTURE_PATTERNS = {
    # ... existing patterns ...
    "Custom Gesture": [1, 0, 1, 0, 1],  # thumb + middle + pinky
}
```

### Code Formatting

The project uses Black formatter with 120-character line width:

```bash
# Format code
make format

# Check formatting
make check

# Run linting
make lint

# Install development dependencies
make install-dev
```
