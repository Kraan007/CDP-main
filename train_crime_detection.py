import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from data_preprocessing import VideoPreprocessor, process_dataset
from model_architecture import create_crime_detection_model, train_model
import logging
import gc
import sys

# Configure logging to show both in file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

def cleanup_memory():
    """Force garbage collection."""
    gc.collect()

def prepare_data(data_dir, preprocessor):
    """Prepare data for training with memory efficiency."""
    try:
        logging.info("Processing dataset...")
        processed_data = process_dataset(data_dir, preprocessor)
        
        # Process each category separately to manage memory
        train_sequences = []
        val_sequences = []
        
        for label, sequences in processed_data.items():
            logging.info(f"Processing {label} sequences...")
            label_idx = {'normal': 0, 'suspicious': 1, 'violent': 2}[label]
            
            if not sequences:
                logging.warning(f"No sequences found for category: {label}")
                continue
                
            # Convert to numpy arrays one sequence at a time
            n_sequences = len(sequences)
            n_train = int(0.8 * n_sequences)
            
            # Shuffle sequences
            np.random.shuffle(sequences)
            
            # Process sequences individually
            for i, seq in enumerate(sequences):
                try:
                    # Convert single sequence to numpy array
                    X_frames = np.array([seq['frames']], dtype=np.float32)
                    X_flows = np.array([seq['flows']], dtype=np.float32)
                    y = np.array([label_idx], dtype=np.int32)
                    
                    # Add to appropriate set
                    if i < n_train:
                        train_sequences.append((X_frames, X_flows, y))
                    else:
                        val_sequences.append((X_frames, X_flows, y))
                    
                    # Periodic cleanup
                    if i % 50 == 0:
                        cleanup_memory()
                        logging.info(f"Processed {i}/{n_sequences} sequences for {label}")
                    
                except Exception as e:
                    logging.error(f"Error processing sequence {i} for {label}: {str(e)}")
                    continue
        
        if not train_sequences or not val_sequences:
            raise ValueError("No valid sequences processed for training/validation")
        
        logging.info(f"Final dataset sizes - Train: {len(train_sequences)}, Val: {len(val_sequences)}")
        return train_sequences, val_sequences
        
    except Exception as e:
        logging.error(f"Error in prepare_data: {str(e)}")
        raise

def create_tf_dataset(sequences, batch_size=4, is_training=True):
    """Create TensorFlow dataset from sequences."""
    try:
        if not sequences:
            raise ValueError("No sequences provided to create dataset")
        
        # Calculate shapes from first sequence
        first_frames, first_flows, _ = sequences[0]
        
        # Convert sequences to arrays for better memory efficiency
        frames_list = []
        flows_list = []
        labels_list = []
        
        for X_frames, X_flows, y in sequences:
            frames_list.append(X_frames[0])
            flows_list.append(X_flows[0])
            labels_list.append(y[0])
        
        # Convert to numpy arrays
        frames_array = np.array(frames_list)
        flows_array = np.array(flows_list)
        labels_array = np.array(labels_list)
        
        # Create dataset from tensors
        dataset = tf.data.Dataset.from_tensor_slices(
            (
                {
                    'frame_input': frames_array,
                    'flow_input': flows_array
                },
                labels_array
            )
        )
        
        # Calculate dataset size
        dataset_size = len(sequences)
        
        if is_training:
            dataset = dataset.shuffle(buffer_size=1000)
        
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        logging.info(f"Created {'training' if is_training else 'validation'} dataset with {dataset_size} samples")
        return dataset, dataset_size
        
    except Exception as e:
        logging.error(f"Error creating dataset: {str(e)}")
        raise

def main():
    try:
        logging.info("Starting training process...")
        
        # Create necessary directories
        Path('models/weights').mkdir(parents=True, exist_ok=True)
        Path('models/architecture').mkdir(parents=True, exist_ok=True)
        Path('models/complete').mkdir(parents=True, exist_ok=True)
        Path('logs').mkdir(exist_ok=True)
        
        # Configure logging to show both in file and console
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/training.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # Enable memory growth for GPU
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logging.info("GPU memory growth enabled")
        else:
            logging.warning("No GPU found, using CPU")
        
        # Initialize preprocessor
        preprocessor = VideoPreprocessor(
            target_size=(128, 128),
            sequence_length=8,
            fps=15,
            batch_size=1
        )
        logging.info("Preprocessor initialized")
        
        # Load and preprocess data
        data_dir = Path('data')
        if not data_dir.exists():
            raise ValueError("Data directory not found")
        
        logging.info("Starting data preparation...")
        train_sequences, val_sequences = prepare_data(data_dir, preprocessor)
        cleanup_memory()
        logging.info("Data preparation completed")
        
        # Create model
        logging.info("Creating model...")
        model = create_crime_detection_model(
            sequence_length=8,
            input_shape=(128, 128, 3),
            num_classes=3
        )
        
        # Create datasets
        logging.info("Creating data generators...")
        train_dataset, train_size = create_tf_dataset(train_sequences, batch_size=4, is_training=True)
        val_dataset, val_size = create_tf_dataset(val_sequences, batch_size=4, is_training=False)
        
        # Calculate steps per epoch
        steps_per_epoch = train_size // 4
        validation_steps = val_size // 4
        
        logging.info(f"Training with {steps_per_epoch} steps per epoch and {validation_steps} validation steps")
        
        # Train model with explicit steps
        logging.info("Starting model training...")
        history = model.fit(
            train_dataset,
            epochs=20,
            steps_per_epoch=steps_per_epoch,
            validation_data=val_dataset,
            validation_steps=validation_steps,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(
                    'models/weights/best_model.weights.h5',
                    monitor='val_loss',
                    save_best_only=True,
                    save_weights_only=True,
                    mode='min',
                    verbose=1
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    'models/complete/best_model.h5',
                    monitor='val_loss',
                    save_best_only=True,
                    save_weights_only=False,
                    mode='min',
                    verbose=1
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True,
                    verbose=1
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.2,
                    patience=3,
                    min_lr=1e-6,
                    verbose=1
                ),
                tf.keras.callbacks.TensorBoard(
                    log_dir='logs/tensorboard',
                    histogram_freq=1,
                    update_freq='epoch',
                    profile_batch=0
                )
            ]
        )
        
        # Save model architecture
        model_json = model.to_json()
        with open('models/architecture/model_architecture.json', 'w') as f:
            f.write(model_json)
        logging.info("Model architecture saved as 'models/architecture/model_architecture.json'")
        
        # Save final weights
        model.save_weights('models/weights/final_model.weights.h5')
        logging.info("Final weights saved as 'models/weights/final_model.weights.h5'")
        
        # Save complete final model
        model.save('models/complete/final_model.h5')
        logging.info("Complete final model saved as 'models/complete/final_model.h5'")
        
        # Print training results
        val_loss = history.history['val_loss'][-1]
        val_acc = history.history['val_accuracy'][-1]
        logging.info(f"Training completed - Final validation loss: {val_loss:.4f}, accuracy: {val_acc:.4f}")
        
    except Exception as e:
        logging.error(f"Critical error in main: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        sys.exit(1) 