# Crime Detection and Prevention System

A real-time crime detection and prevention system using deep learning and computer vision. The system analyzes video feeds to detect and classify suspicious and violent activities, providing immediate alerts and monitoring capabilities.

## Features

- Real-time video monitoring and analysis
- Detection of three activity types: normal, suspicious, and violent
- Live dashboard with activity metrics and alerts
- SMS notifications for suspicious/violent activities (via Twilio)
- Efficient frame processing with optical flow analysis
- User-friendly Streamlit interface
- Configurable alert thresholds and camera settings

## System Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended for optimal performance)
- Webcam or video input device
- Windows/Linux/MacOS

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/Crime-Detection-and-Prevention.git
cd Crime-Detection-and-Prevention
```

2. Create and activate a virtual environment:
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux/MacOS
python -m venv venv
source venv/bin/activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Project Structure

```
Crime-Detection-and-Prevention/
├── data/                      # Training data directory
│   ├── normal/               # Normal activity videos
│   ├── suspicious/           # Suspicious activity videos
│   └── violent/              # Violent activity videos
├── models/                   # Saved model files
│   ├── weights/             # Model weights files
│   │   ├── best_model.weights.h5
│   │   └── final_model.weights.h5
│   ├── architecture/        # Model architecture files
│   │   └── model_architecture.json
│   └── complete/           # Complete model files
│       ├── best_model.h5
│       └── final_model.h5
├── logs/                    # Training and runtime logs
├── config.json              # System configuration
├── data_preprocessing.py    # Data preprocessing utilities
├── model_architecture.py    # Model architecture definition
├── train_crime_detection.py # Model training script
├── real_time_monitor.py     # Real-time monitoring dashboard
├── requirements.txt         # Project dependencies
└── README.md               # Project documentation
```

## Configuration

The system can be configured through `config.json`:

```json
{
    "alert_threshold": 0.8,
    "twilio_enabled": false,
    "camera_settings": {
        "resolution": [1280, 720],
        "fps": 30
    },
    "model_settings": {
        "sequence_length": 16,
        "input_shape": [224, 224, 3],
        "confidence_threshold": 0.6
    }
}
```

### Twilio Setup (Optional)

To enable SMS alerts:
1. Create a Twilio account
2. Update `config.json` with your credentials:
```json
{
    "twilio_enabled": true,
    "twilio_account_sid": "your_account_sid",
    "twilio_auth_token": "your_auth_token",
    "twilio_from_number": "your_twilio_number",
    "twilio_to_number": "recipient_number"
}
```

## Usage

### Model Training

1. Create necessary directories:
```bash
mkdir -p models/weights models/architecture models/complete logs
```

2. Organize your training videos in the `data` directory under appropriate categories
3. Run the training script:
```bash
python train_crime_detection.py
```

The script will:
- Preprocess the video data
- Train the model
- Save model files in the following locations:
  - `models/weights/best_model.weights.h5`: Best weights during training
  - `models/weights/final_model.weights.h5`: Final weights after training
  - `models/architecture/model_architecture.json`: Model architecture
  - `models/complete/best_model.h5`: Complete best model
  - `models/complete/final_model.h5`: Complete final model
- Generate training logs in `logs/training.log`

### Real-time Monitoring

Start the monitoring dashboard:

```bash
streamlit run real_time_monitor.py
```

The system will automatically look for model files in the following order:
1. `models/complete/best_model.h5`
2. `models/complete/final_model.h5`
3. `models/weights/best_model.weights.h5`
4. `models/weights/final_model.weights.h5`

The dashboard provides:
- Live video feed with activity detection
- Real-time metrics and alerts
- Activity history
- Configurable alert thresholds

## Model Architecture

The system uses a hybrid CNN-LSTM architecture:
- MobileNetV2 for spatial feature extraction
- Custom FlowFeatureExtractor for optical flow analysis
- LSTM layers for temporal pattern recognition
- Dense layers for final classification

### Key Components:

1. **Frame Processing**:
   - Input shape: (8, 128, 128, 3)
   - MobileNetV2 backbone (α=0.35)
   - Batch normalization and dropout

2. **Optical Flow Analysis**:
   - Consecutive frame analysis
   - Custom FlowFeatureExtractor
   - 2D convolution and pooling

3. **Temporal Analysis**:
   - LSTM layers with regularization
   - Sequence padding
   - Dropout for regularization

## Development

### Adding New Features

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Submit a pull request

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Add docstrings for new functions
- Include logging for important operations

## Troubleshooting

### Common Issues

1. **GPU Memory Errors**:
   - Reduce batch size in `config.json`
   - Enable memory growth in TensorFlow

2. **Model Loading Errors**:
   - Ensure model files are in the correct location
   - Check model architecture compatibility

3. **Camera Access Issues**:
   - Verify camera ID in the dashboard
   - Check camera permissions

### Debug Mode

Enable detailed logging:
```python
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting pull requests.

## Acknowledgments

- TensorFlow team for the deep learning framework
- Streamlit team for the dashboard framework
- OpenCV community for computer vision tools

## Contact

For questions and support, please open an issue in the GitHub repository. 