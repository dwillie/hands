# Hand Tracking 3D

Real-time 3D hand tracking and gesture recognition using Python, MediaPipe, and webcam. Provides accurate finger skeleton data, calibrated depth coordinates, gesture detection, and comprehensive APIs for integration.

## ✨ Features

### 🤲 Hand Tracking

- **Real-time 3D hand detection** using MediaPipe and webcam
- **Multi-hand support** - tracks up to 2 hands simultaneously
- **21 landmark points** per hand with XYZ coordinates
- **Bone length analysis** - gesture-resistant depth calculation
- **High accuracy** - optimized camera settings for best detection

### 📏 Depth Calibration

- **Smart Z-axis calibration** based on hand scale (bone lengths)
- **Dynamic calibration** - automatically learns depth range as you use it
- **Manual calibration** - set near/far distances with simple keypresses
- **Gesture-independent** - fist, open palm, pointing don't affect depth readings
- **Occlusion-resistant** - ignores unreliable measurements

### 🤘 Gesture Recognition

- **11+ gesture patterns** including fist, peace sign, thumbs up, rock on
- **Real-time detection** with instant visual feedback
- **Finger extension data** - raw [1,0,1,0,1] arrays exposed
- **Extensible system** - easily add custom gestures
- **Pattern-based matching** - simple array comparisons

### 🌐 APIs & Streaming

- **WebSocket streaming** - real-time data push on `ws://localhost:8765`
- **HTTP REST API** - pull data on demand via `http://localhost:8000`
- **JSON export** - save hand data with coordinates and gestures
- **Multi-client support** - broadcast to multiple WebSocket connections

### 🎨 Visual Interface

- **Live video feed** with hand skeleton overlay
- **Gesture labels** - shows detected gesture names in real-time
- **Coordinate display** - XYZ positions and finger patterns
- **Calibration status** - visual feedback for depth setup
- **Color-coded feedback** - different colors for recognized vs unknown gestures

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd finger-track

# Create and activate conda environment
conda env create -f environment.yml
conda activate finger-track
```

### Run the Application

```bash
python main.py
```

The application will:

1. **Scan for cameras** and select the best available one
2. **Start WebSocket server** on port 8765
3. **Start HTTP API server** on port 8000
4. **Open camera window** with real-time hand tracking

## 🎮 Controls

### Keyboard Controls

- **`Q`** - Quit the application
- **`N`** - Manually calibrate NEAR distance (hands close to camera)
- **`F`** - Manually calibrate FAR distance (hands far from camera)  
- **`D`** - Toggle dynamic calibration (auto min/max tracking)
- **`E`** - Export current hand data to JSON file

### Window Controls

- **Click X** - Close window and exit application
- **Dynamic calibration** - ON by default, automatically learns your depth range

## 📊 Data Format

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

## 🤘 Supported Gestures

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
| Rock On | `[1, 0, 0, 0, 1]` | Thumb + pinky up 🤘 |
| I Love You | `[1, 1, 0, 0, 1]` | ASL "I Love You" 🤟 |

## 🌐 API Reference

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

## 🔧 Configuration

### Camera Settings

The application automatically:

- **Scans available cameras** and selects the best one
- **Sets optimal resolution** (1280x720 or highest available)
- **Configures camera properties** for hand tracking:
  - Auto exposure for lighting adaptation
  - Increased brightness and contrast
  - Autofocus enabled
  - Minimum zoom for maximum field of view

### Depth Calibration

- **Dynamic calibration** (default) - automatically learns depth range
- **Manual calibration** - use `N` and `F` keys to set specific distances
- **Bone length based** - uses total finger bone lengths for consistent depth

### Adding Custom Gestures

Add new gestures to the `GESTURE_PATTERNS` dictionary in `main.py`:

```python
GESTURE_PATTERNS = {
    # ... existing patterns ...
    "Custom Gesture": [1, 0, 1, 0, 1],  # thumb + middle + pinky
}
```

## 🛠️ Development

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

### Project Structure

```
finger-track/
├── main.py                 # Main application
├── environment.yml         # Conda dependencies
├── pyproject.toml         # Black/isort configuration
├── .pre-commit-config.yaml # Git hooks
├── Makefile               # Development commands
└── README.md              # This file
```

## 📋 Requirements

### Hardware

- **Webcam** (built-in or USB)
- **Python 3.9+**
- **macOS/Linux/Windows** (tested on macOS)

### Software Dependencies

- **MediaPipe** - Hand tracking ML model
- **OpenCV** - Camera and image processing
- **NumPy** - Mathematical operations
- **FastAPI** - HTTP API server
- **WebSockets** - Real-time streaming
- **Black/isort** - Code formatting (development)

## 🔍 Troubleshooting

### Camera Issues

- **No camera detected**: Check camera permissions and connections
- **Poor detection**: Ensure good lighting and camera is clean
- **Low FPS**: Try lower resolution or close other camera applications

### Calibration Issues

- **Inaccurate depth**: Recalibrate with `N` and `F` keys
- **Gestures not detected**: Ensure all fingers are visible to camera
- **Depth jumping**: Enable dynamic calibration with `D` key

### Network Issues

- **WebSocket connection fails**: Check if port 8765 is available
- **HTTP API not accessible**: Check if port 8000 is available
- **Firewall blocking**: Allow Python through firewall

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run `make format` and `make lint`
5. Submit a pull request

## 📄 License

This project is open source. Feel free to use, modify, and distribute.

## 🙏 Acknowledgments

- **MediaPipe** team for excellent hand tracking models
- **OpenCV** community for computer vision tools
- **FastAPI** for the amazing web framework
