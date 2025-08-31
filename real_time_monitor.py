import cv2
import numpy as np
import tensorflow as tf
import streamlit as st
import threading
import queue
import time
from datetime import datetime
import json
import logging
from pathlib import Path
from data_preprocessing import VideoPreprocessor
from model_architecture import create_crime_detection_model, FlowFeatureExtractor, SequencePadding
import pandas as pd
import plotly.graph_objects as go
from twilio.rest import Client
import sys

# Configure logging
logging.basicConfig(
    filename='crime_detection.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class CrimeDetectionSystem:
    def __init__(self, weights_path, config_path='config.json'):
        self.load_config(config_path)
        
        try:
            # Register custom objects
            custom_objects = {
                'FlowFeatureExtractor': FlowFeatureExtractor,
                'SequencePadding': SequencePadding
            }
            
            # Try loading complete model first
            try:
                self.model = tf.keras.models.load_model('models/complete/best_model.h5', custom_objects=custom_objects)
                logging.info("Complete model loaded from models/complete/best_model.h5")
            except Exception as e1:
                logging.warning(f"Could not load best_model.h5: {str(e1)}")
                try:
                    self.model = tf.keras.models.load_model('models/complete/final_model.h5', custom_objects=custom_objects)
                    logging.info("Complete model loaded from models/complete/final_model.h5")
                except Exception as e2:
                    logging.warning(f"Could not load final_model.h5: {str(e2)}")
                    # Create new model as fallback
                    logging.info("Creating new model...")
                    self.model = create_crime_detection_model(
                        sequence_length=8,
                        input_shape=(128, 128, 3),
                        num_classes=3
                    )
                    
                    # Try loading weights
                    try:
                        self.model.load_weights('models/weights/best_model.weights.h5')
                        logging.info("Model weights loaded from models/weights/best_model.weights.h5")
                    except Exception as e3:
                        try:
                            self.model.load_weights('models/weights/final_model.weights.h5')
                            logging.info("Model weights loaded from models/weights/final_model.weights.h5")
                        except Exception as e4:
                            try:
                                self.model.load_weights(weights_path)
                                logging.info(f"Model weights loaded from {weights_path}")
                            except Exception as e5:
                                logging.error("Failed to load model weights from any source")
                                raise e5
            
            # Ensure model is compiled
            if not self.model.optimizer:
                self.model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                logging.info("Model compiled successfully")
            
            # Create a dummy input to ensure model is built
            dummy_frames = np.zeros((1, 8, 128, 128, 3))
            dummy_flows = np.zeros((1, 7, 128, 128, 2))
            _ = self.model.predict({'frame_input': dummy_frames, 'flow_input': dummy_flows}, verbose=0)
            logging.info("Model architecture built and verified")
            
        except Exception as e:
            logging.error(f"Error initializing model: {str(e)}")
            raise
        
        self.preprocessor = VideoPreprocessor(
            target_size=(128, 128),
            sequence_length=8,
            fps=15,
            batch_size=1
        )
        self.frame_buffer = queue.Queue(maxsize=32)
        self.predictions = queue.Queue(maxsize=100)
        self.alert_history = []
        self.is_running = False
        self.cap = None  # Initialize camera capture as None
        
        # Initialize Twilio client for SMS alerts
        if self.config.get('twilio_enabled', False):
            self.twilio_client = Client(
                self.config['twilio_account_sid'],
                self.config['twilio_auth_token']
            )
    
    def load_config(self, config_path):
        """Load configuration from JSON file."""
        try:
            with open(config_path) as f:
                self.config = json.load(f)
            logging.info("Configuration loaded successfully")
        except Exception as e:
            logging.error(f"Error loading config: {str(e)}")
            # Use default configuration
            self.config = {
                'alert_threshold': 0.8,
                'twilio_enabled': False,
                'camera_settings': {
                    'resolution': [1280, 720],
                    'fps': 30
                },
                'model_settings': {
                    'sequence_length': 8,
                    'input_shape': [128, 128, 3],
                    'confidence_threshold': 0.6
                }
            }
            logging.info("Using default configuration")
    
    def send_alert(self, alert_type, confidence):
        """Send alert via SMS and save to history."""
        try:
            timestamp = datetime.now()
            alert = {
                'timestamp': timestamp,
                'type': alert_type,
                'confidence': float(confidence)  # Ensure confidence is float
            }
            self.alert_history.append(alert)
            
            # Send SMS if enabled
            if self.config.get('twilio_enabled', False):
                message = f"ALERT: {alert_type} activity detected with {confidence:.2f}% confidence at {timestamp}"
                self.twilio_client.messages.create(
                    body=message,
                    from_=self.config['twilio_from_number'],
                    to=self.config['twilio_to_number']
                )
            
            logging.info(f"Alert sent: {alert}")
        except Exception as e:
            logging.error(f"Error sending alert: {str(e)}")
    
    def process_frame(self, frame):
        """Process a single frame and return predictions."""
        try:
            # Preprocess frame
            processed_frame = self.preprocessor.process_single_frame(frame)
            if processed_frame is None:
                return None, None
            
            # Add to frame buffer
            if self.frame_buffer.full():
                self.frame_buffer.get()
            self.frame_buffer.put(processed_frame)
            
            # If we have enough frames, make prediction
            if self.frame_buffer.qsize() >= 8:  # Changed from 16 to 8 to match sequence_length
                frames = list(self.frame_buffer.queue)[-8:]  # Take last 8 frames
                frames = np.array(frames)
                
                # Create optical flow for the sequence
                flows = []
                for i in range(len(frames)-1):
                    flow = cv2.calcOpticalFlowFarneback(
                        cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY),
                        cv2.cvtColor(frames[i+1], cv2.COLOR_RGB2GRAY),
                        None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    flows.append(flow)
                flows = np.array(flows)
                
                # Make prediction
                prediction = self.model.predict(
                    {
                        'frame_input': np.expand_dims(frames, axis=0),
                        'flow_input': np.expand_dims(flows, axis=0)
                    },
                    verbose=0
                )
                
                # Get prediction class and confidence
                pred_class = np.argmax(prediction[0])
                confidence = prediction[0][pred_class]
                
                # Map class index to label
                labels = ['normal', 'suspicious', 'violent']
                label = labels[pred_class]
                
                # Add to predictions queue
                if self.predictions.full():
                    self.predictions.get()
                self.predictions.put((label, confidence))
                
                # Check if alert should be sent
                if label != 'normal' and confidence > self.config['alert_threshold']:
                    self.send_alert(label, confidence * 100)
                
                return label, confidence
            
            return None, None
            
        except Exception as e:
            logging.error(f"Error processing frame: {str(e)}")
            return None, None
    
    def start_monitoring(self, camera_id=0):
        """Start the monitoring system."""
        try:
            self.is_running = True
            self.cap = cv2.VideoCapture(camera_id)
            
            while self.is_running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                label, confidence = self.process_frame(frame)
                
                # Draw on frame
                if label is not None:
                    self.draw_overlay(frame, label, confidence)
                
                # Display frame
                cv2.imshow('Crime Detection Monitor', frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Check if monitoring should stop
                if not self.is_running:
                    break
            
            # Cleanup
            self.stop_monitoring()
            
        except Exception as e:
            logging.error(f"Error in monitoring: {str(e)}")
            self.stop_monitoring()
    
    def stop_monitoring(self):
        """Stop monitoring and release resources."""
        self.is_running = False
        
        # Release camera if it exists
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
            self.cap = None
        
        # Close all OpenCV windows
        cv2.destroyAllWindows()
        
        # Clear queues
        while not self.frame_buffer.empty():
            try:
                self.frame_buffer.get_nowait()
            except queue.Empty:
                break
        
        while not self.predictions.empty():
            try:
                self.predictions.get_nowait()
            except queue.Empty:
                break
    
    def draw_overlay(self, frame, label, confidence):
        """Draw information overlay on frame."""
        height, width = frame.shape[:2]
        
        # Draw background rectangle
        cv2.rectangle(frame, (0, 0), (width, 60), (0, 0, 0), -1)
        
        # Draw status text
        color = (0, 255, 0) if label == 'normal' else (0, 165, 255) if label == 'suspicious' else (0, 0, 255)
        cv2.putText(frame, f"Status: {label.upper()}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}%", (width - 250, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

def main():
    st.title("Crime Detection Dashboard")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    camera_id = st.sidebar.selectbox("Select Camera", options=[0, 1, 2, 3])
    alert_threshold = st.sidebar.slider("Alert Threshold", 0.0, 1.0, 0.8)
    
    # Initialize system
    try:
        system = CrimeDetectionSystem('models/weights/best_model.weights.h5')
        st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return
    
    # Create columns for start and stop buttons
    col1, col2 = st.sidebar.columns(2)
    start_button = col1.button("Start Monitoring")
    stop_button = col2.button("Stop Monitoring")
    
    # Create placeholder for status
    status_placeholder = st.sidebar.empty()
    
    # Create placeholder for video feed
    video_placeholder = st.empty()
    
    # Create placeholders for metrics
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    normal_count = metric_col1.metric("Normal Events", 0)
    suspicious_count = metric_col2.metric("Suspicious Events", 0)
    violent_count = metric_col3.metric("Violent Events", 0)
    
    # Create placeholder for alert history
    alert_placeholder = st.empty()
    
    # Session state for monitoring status and thread
    if 'monitoring_active' not in st.session_state:
        st.session_state.monitoring_active = False
    if 'monitoring_thread' not in st.session_state:
        st.session_state.monitoring_thread = None
    
    def stop_monitoring():
        """Safely stop the monitoring process."""
        if st.session_state.monitoring_active:
            st.session_state.monitoring_active = False
            system.stop_monitoring()  # Call the system's stop_monitoring method
            status_placeholder.warning("Stopping monitoring...")
            
            # Wait for thread to complete
            if st.session_state.monitoring_thread and st.session_state.monitoring_thread.is_alive():
                st.session_state.monitoring_thread.join(timeout=5)
                if st.session_state.monitoring_thread.is_alive():
                    logging.warning("Monitoring thread did not stop gracefully")
            
            status_placeholder.info("Monitoring Stopped")
            st.session_state.monitoring_thread = None
            
            # Clear metrics
            normal_count.metric("Normal Events", 0)
            suspicious_count.metric("Suspicious Events", 0)
            violent_count.metric("Violent Events", 0)
            alert_placeholder.empty()
    
    # Handle stop button with cleanup
    if stop_button:
        stop_monitoring()
        # Force cleanup
        cv2.destroyAllWindows()
        if hasattr(system, 'cap') and system.cap is not None:
            system.cap.release()
        st.stop()
    
    if start_button and not st.session_state.monitoring_active:
        st.session_state.monitoring_active = True
        status_placeholder.success("Monitoring Active")
        
        # Start monitoring in a separate thread
        monitoring_thread = threading.Thread(
            target=system.start_monitoring,
            args=(camera_id,),
            daemon=True
        )
        monitoring_thread.start()
        st.session_state.monitoring_thread = monitoring_thread
        
        try:
            while st.session_state.monitoring_active:
                # Update metrics
                predictions = list(system.predictions.queue)
                if predictions:
                    normal_count.metric("Normal Events",
                                     len([p for p in predictions if p[0] == 'normal']))
                    suspicious_count.metric("Suspicious Events",
                                         len([p for p in predictions if p[0] == 'suspicious']))
                    violent_count.metric("Violent Events",
                                       len([p for p in predictions if p[0] == 'violent']))
                
                # Update alert history with error handling
                if system.alert_history:
                    try:
                        df = pd.DataFrame(system.alert_history)
                        # Format timestamp and confidence
                        df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
                        df['confidence'] = df['confidence'].map('{:.2%}'.format)
                        alert_placeholder.dataframe(df)
                    except Exception as e:
                        logging.error(f"Error updating alert history: {str(e)}")
                
                # Add check for thread status
                if not monitoring_thread.is_alive():
                    logging.info("Monitoring thread has stopped")
                    break
                
                time.sleep(0.1)
                
                # Check if stop button was pressed
                if not st.session_state.monitoring_active:
                    system.stop_monitoring()  # Ensure resources are released
                    break
        
        except Exception as e:
            st.error(f"Error during monitoring: {str(e)}")
            stop_monitoring()
            st.stop()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"Application error: {str(e)}")
        # Ensure cleanup on error
        cv2.destroyAllWindows()
        if 'system' in locals() and hasattr(system, 'cap') and system.cap is not None:
            system.cap.release()
        sys.exit(1) 