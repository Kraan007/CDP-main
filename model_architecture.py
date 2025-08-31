import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, TimeDistributed, Input, Concatenate,
    Conv2D, MaxPooling2D, Flatten, GlobalAveragePooling2D, Layer,
    BatchNormalization
)
from tensorflow.keras.models import Model
import logging
import os

logging.basicConfig(level=logging.INFO)

class FlowFeatureExtractor(Layer):
    """Lightweight custom layer for processing optical flow data."""
    
    def __init__(self, **kwargs):
        super(FlowFeatureExtractor, self).__init__(**kwargs)
        self.conv1 = None
        self.bn1 = None
        self.pool1 = None
        self.conv2 = None
        self.bn2 = None
        self.pool2 = None
        self.gap = None
        
    def build(self, input_shape):
        # Initialize layers here to ensure proper building
        self.conv1 = Conv2D(8, (3, 3), activation='relu', padding='same')
        self.bn1 = BatchNormalization()
        self.pool1 = MaxPooling2D((2, 2))
        self.conv2 = Conv2D(16, (3, 3), activation='relu', padding='same')
        self.bn2 = BatchNormalization()
        self.pool2 = MaxPooling2D((2, 2))
        self.gap = GlobalAveragePooling2D()
        
        # Build each layer
        self.conv1.build(input_shape)
        conv1_output_shape = self.conv1.compute_output_shape(input_shape)
        self.bn1.build(conv1_output_shape)
        pool1_output_shape = self.pool1.compute_output_shape(conv1_output_shape)
        self.conv2.build(pool1_output_shape)
        conv2_output_shape = self.conv2.compute_output_shape(pool1_output_shape)
        self.bn2.build(conv2_output_shape)
        
        super(FlowFeatureExtractor, self).build(input_shape)
    
    def call(self, inputs, training=None):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.pool2(x)
        return self.gap(x)
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], 16)
    
    def get_config(self):
        config = super(FlowFeatureExtractor, self).get_config()
        return config
    
    @classmethod
    def from_config(cls, config):
        return cls(**config)

class SequencePadding(Layer):
    """Custom layer for padding sequences."""
    
    def __init__(self, **kwargs):
        super(SequencePadding, self).__init__(**kwargs)
    
    def build(self, input_shape):
        super(SequencePadding, self).build(input_shape)
    
    def call(self, inputs):
        padding = tf.zeros_like(inputs[:, :1, :])
        return tf.concat([inputs, padding], axis=1)
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1] + 1, input_shape[2])
    
    def get_config(self):
        return super(SequencePadding, self).get_config()

def create_crime_detection_model(sequence_length=8, input_shape=(128, 128, 3), num_classes=3):
    """Create a lightweight hybrid CNN-LSTM model for crime detection."""
    
    # Input layers with reduced dimensions
    frame_input = Input(shape=(sequence_length,) + input_shape, name='frame_input')
    flow_input = Input(shape=(sequence_length-1,) + input_shape[:2] + (2,), name='flow_input')
    
    # MobileNetV2 feature extractor with alpha=0.35 for lighter model
    mobilenet = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet',
        pooling='avg',
        alpha=0.35
    )
    
    # Freeze only the first 100 layers
    for layer in mobilenet.layers[:100]:
        layer.trainable = False
    
    # Extract spatial features from frames
    frame_features = TimeDistributed(mobilenet, name='time_distributed')(frame_input)
    
    # Process optical flow frames
    flow_extractor = FlowFeatureExtractor()
    flow_features = TimeDistributed(flow_extractor, name='time_distributed_1')(flow_input)
    
    # Pad flow features
    flow_features = SequencePadding(name='sequence_padding')(flow_features)
    
    # Combine features
    combined_features = Concatenate(axis=2, name='concatenate')([frame_features, flow_features])
    
    # First LSTM layer with return sequences
    x = LSTM(64, 
             return_sequences=True,
             kernel_regularizer=tf.keras.regularizers.l2(1e-5),
             recurrent_regularizer=tf.keras.regularizers.l2(1e-5),
             name='lstm')(combined_features)
    x = BatchNormalization(name='batch_normalization_2')(x)
    
    # Second LSTM layer
    x = LSTM(32,
             kernel_regularizer=tf.keras.regularizers.l2(1e-5),
             recurrent_regularizer=tf.keras.regularizers.l2(1e-5),
             name='lstm_1')(x)
    x = BatchNormalization(name='batch_normalization_3')(x)
    
    # First Dense layer
    x = Dense(32, activation='relu', name='dense')(x)
    x = BatchNormalization(name='batch_normalization_4')(x)
    x = Dropout(0.3, name='dropout')(x)
    
    # Second Dense layer
    x = Dense(16, activation='relu', name='dense_1')(x)
    x = BatchNormalization(name='batch_normalization_5')(x)
    x = Dropout(0.3, name='dropout_1')(x)
    
    # Output layer
    outputs = Dense(3, activation='softmax', name='dense_2')(x)
    
    # Create model
    model = Model(inputs=[frame_input, flow_input], outputs=outputs, name='crime_detection_model')
    
    # Configure optimizer with gradient clipping
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=0.001,
        clipnorm=1.0
    )
    
    # Compile model with mixed precision
    if tf.config.list_physical_devices('GPU'):
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model(model, train_dataset, val_dataset, epochs=20):
    """Train the model with optimized settings."""
    
    # Create logs directory
    if not os.path.exists('./logs'):
        os.makedirs('./logs')
    
    # Configure callbacks
    callbacks = [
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
        tf.keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir='./logs',
            histogram_freq=1,
            update_freq='epoch',
            profile_batch=0
        )
    ]
    
    try:
        # Enable memory growth for GPU if available
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as e:
                    logging.warning(f"GPU memory growth setting failed: {str(e)}")
        
        # Configure dataset for performance
        AUTOTUNE = tf.data.AUTOTUNE
        train_dataset = (train_dataset
            .prefetch(AUTOTUNE)
            .cache()
            .shuffle(1000))
        
        val_dataset = val_dataset.prefetch(AUTOTUNE).cache()
        
        # Train the model
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        return history
        
    except Exception as e:
        logging.error(f"Error during training: {str(e)}")
        raise e 