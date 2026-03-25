import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import load_and_prepare_data
from src.model import create_model
from src.train import train_model, plot_training_history

def simple_training():
    print("Starting simple training...")
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load data with absolute path
    print("1. Loading data...")
    data_path = os.path.join(script_dir, 'data', 'processed')
    print(f"Looking for data in: {data_path}")
    
    if not os.path.exists(data_path):
        print(f"Error: Data directory not found at {data_path}")
        print("Please ensure the data/processed directory exists with subfolders for each class")
        return
    
    data_info = load_and_prepare_data(
        data_path=data_path,
        img_size=(224, 224),
        batch_size=32
    )
    
    print("2. Creating model...")
    model = create_model(
        model_type='vgg16',
        input_shape=(224, 224, 3),
        num_classes=5,
        learning_rate=0.001
    )
    
    print("3. Starting training...")
    history = train_model(
        model=model,
        train_generator=data_info['train_generator'],
        val_generator=data_info['val_generator'],
        epochs=10,  # Reduced for testing
        model_save_path="models/waste_classifier.h5"
    )
    
    print("4. Plotting results...")
    plot_training_history(history)
    
    print("Training completed successfully!")
    return history

if __name__ == "__main__":
    simple_training()