import cv2
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
import logging
import gc
import os

logging.basicConfig(level=logging.INFO)

class VideoPreprocessor:
    def __init__(self, target_size=(128, 128), sequence_length=8, fps=15, batch_size=1):
        self.target_size = target_size
        self.sequence_length = sequence_length
        self.fps = fps
        self.batch_size = batch_size

    def cleanup_memory(self):
        """Force garbage collection."""
        gc.collect()

    def process_single_frame(self, frame):
        """Process a single frame for real-time prediction."""
        try:
            # Resize frame
            frame = cv2.resize(frame, self.target_size)
            
            # Convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Normalize and ensure float32
            frame = frame.astype(np.float32) / 255.0
            
            # Preprocess for ResNet50
            frame = preprocess_input(frame)
            
            return frame
        except Exception as e:
            logging.error(f"Error processing frame: {str(e)}")
            return None

    def extract_frames(self, video_path):
        """Extract frames from video at specified FPS with memory efficiency."""
        frames = []
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")

            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            sample_interval = max(1, int(30 // self.fps))
            
            # Process frames one at a time
            frame_count = 0
            while frame_count < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % sample_interval == 0:
                    # Process frame
                    processed_frame = self.process_single_frame(frame)
                    if processed_frame is not None:
                        frames.append(processed_frame)
                        
                        # Periodic cleanup
                        if len(frames) % 50 == 0:
                            self.cleanup_memory()
                
                frame_count += 1
                
                # Log progress
                if frame_count % 100 == 0:
                    logging.info(f"Processed {frame_count}/{total_frames} frames")
            
            cap.release()
            
            if len(frames) < self.sequence_length:
                raise ValueError(f"Not enough frames extracted: {len(frames)}")
                
            return np.array(frames, dtype=np.float32)
            
        except Exception as e:
            logging.error(f"Error extracting frames from {video_path}: {str(e)}")
            if 'cap' in locals():
                cap.release()
            raise e

    def compute_optical_flow(self, frames):
        """Compute optical flow between consecutive frames with memory efficiency."""
        flows = []
        try:
            prev_frame = frames[0]
            
            for i, frame in enumerate(frames[1:]):
                # Convert to grayscale
                prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_RGB2GRAY)
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                
                # Compute flow
                flow = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                
                flows.append(flow.astype(np.float32))
                prev_frame = frame
                
                # Periodic cleanup
                if i % 50 == 0:
                    self.cleanup_memory()
            
            return np.array(flows, dtype=np.float32)
            
        except Exception as e:
            logging.error(f"Error computing optical flow: {str(e)}")
            raise e

    def create_sequences(self, frames, optical_flows):
        """Create sequences of frames with their optical flows with memory efficiency."""
        sequences = []
        try:
            n_sequences = len(frames) - self.sequence_length + 1
            
            for i in range(0, n_sequences):
                sequence = frames[i:i + self.sequence_length]
                flow_sequence = optical_flows[i:i + self.sequence_length - 1]
                
                sequences.append({
                    'frames': sequence,
                    'flows': flow_sequence
                })
                
                # Periodic cleanup
                if i % 50 == 0:
                    self.cleanup_memory()
                
                # Log progress
                if i % 10 == 0:
                    logging.info(f"Created sequences {i}/{n_sequences}")
            
            return sequences
            
        except Exception as e:
            logging.error(f"Error creating sequences: {str(e)}")
            raise e

    def process_video(self, video_path):
        """Process entire video and return sequences with memory efficiency."""
        logging.info(f"Processing video: {video_path}")
        
        try:
            # Extract frames with progress logging
            logging.info("Extracting frames...")
            frames = self.extract_frames(video_path)
            self.cleanup_memory()
            
            if len(frames) < self.sequence_length:
                raise ValueError(f"Video too short: {video_path}")
            
            # Compute optical flow with progress logging
            logging.info("Computing optical flow...")
            optical_flows = self.compute_optical_flow(frames)
            self.cleanup_memory()
            
            # Create sequences with progress logging
            logging.info("Creating sequences...")
            sequences = self.create_sequences(frames, optical_flows)
            self.cleanup_memory()
            
            logging.info(f"Created {len(sequences)} sequences")
            return sequences
            
        except Exception as e:
            logging.error(f"Error processing {video_path}: {str(e)}")
            raise e

def process_dataset(data_dir, preprocessor):
    """Process all videos in the dataset directory with memory efficiency."""
    data_dir = Path(data_dir)
    processed_data = {
        'normal': [],
        'suspicious': [],
        'violent': []
    }
    
    for category in processed_data.keys():
        category_dir = data_dir / category
        if not category_dir.exists():
            continue
        
        video_files = list(category_dir.glob('*.mp4'))
        for i, video_path in enumerate(video_files):
            try:
                logging.info(f"Processing {category} video {i+1}/{len(video_files)}: {video_path}")
                sequences = preprocessor.process_video(str(video_path))
                processed_data[category].extend(sequences)
                preprocessor.cleanup_memory()
            except Exception as e:
                logging.error(f"Error processing {video_path}: {str(e)}")
                continue
    
    return processed_data 