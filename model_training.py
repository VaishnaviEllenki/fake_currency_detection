import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import argparse

def create_model(input_shape=(224, 224, 3)):
    """
    Defines the CNN architecture for fake currency detection.
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(2, 2),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Block 4
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Classification Head
        Flatten(),
        Dropout(0.5), # Prevent overfitting
        Dense(512, activation='relu'),
        Dense(1, activation='sigmoid') # Binary classification: Genuine vs Fake
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def generate_mock_model(save_path='currency_model.h5'):
    """
    Creates a model with random weights to allow the web app to function
    before a real dataset is provided.
    """
    print("Generating mock model for demonstration purposes...")
    model = create_model()
    # No training happens here, just saving the initialized architecture
    
    # To avoid tf.keras UserWarning, we can just save it. It will work.
    model.save(save_path)
    print(f"Mock model saved to {save_path}")

def train_model(dataset_dir, epochs=15, batch_size=32):
    """
    Full training pipeline to be run when a dataset is available.
    """
    print(f"Starting training on dataset in {dataset_dir}")
    
    # Data Augmentation to improve robustness against lighting, zoom, rotation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2 # 80% training, 20% validation
    )
    
    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='binary',
        subset='training'
    )
    
    validation_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation'
    )
    
    model = create_model()
    
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // batch_size,
        epochs=epochs
    )
    
    model.save('currency_model.h5')
    print("Training complete. Model saved as currency_model.h5")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Fake Currency CNN')
    parser.add_argument('--mock', action='store_true', help='Generate a mock model')
    parser.add_argument('--dataset', type=str, help='Path to dataset directory')
    
    args = parser.parse_args()
    
    if args.mock:
        generate_mock_model()
    elif args.dataset:
        train_model(args.dataset)
    else:
        print("Please specify --mock to generate a dummy model, or --dataset <path> to train.")
