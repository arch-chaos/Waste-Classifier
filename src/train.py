import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, TensorBoard
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

from data_loader import load_and_prepare_data
from model import create_model


def train_model(model, train_generator, val_generator, epochs=50, model_save_path="models/waste_classifier.h5"):
    
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        TensorBoard(
            log_dir=f"logs/fit/{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            histogram_freq=1
        )
    ]
    
    # Train the model
    print("Starting training...")
    history = model.fit(
        train_generator,
        epochs=epochs,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def plot_training_history(history):
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot training & validation accuracy
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot training & validation loss
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)  # Create results directory if it doesn't exist
    plt.savefig('results/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def save_training_config(config, filepath="results/training_config.json"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=4)


def main():
    
    # Configuration
    config = {
        'data_path': '../data/processed',
        'model_type': 'vgg16',  # Options: 'custom', 'vgg16', 'resnet50', 'mobilenetv2', 'advanced'
        'input_shape': (224, 224, 3),
        'num_classes': 5,
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'test_size': 0.2,
        'val_size': 0.2
    }
    
    # Ensure results directory exists
    os.makedirs('results', exist_ok=True)
    
    print("Loading and preparing data...")
    data_info = load_and_prepare_data(
        data_path=config['data_path'],
        test_size=config['test_size'],
        val_size=config['val_size'],
        img_size=config['input_shape'][:2],
        batch_size=config['batch_size']
    )
    
    print("Creating model...")
    model = create_model(
        model_type=config['model_type'],
        input_shape=config['input_shape'],
        num_classes=config['num_classes'],
        learning_rate=config['learning_rate']
    )
    
    print(f"Model built with {model.count_params():,} parameters")
    print(model.summary())
    
    print("Starting training...")
    history = train_model(
        model=model,
        train_generator=data_info['train_generator'],
        val_generator=data_info['val_generator'],
        epochs=config['epochs'],
        model_save_path="models/waste_classifier.h5"
    )
    
    print("Plotting training history...")
    plot_training_history(history)
    
    print("Saving training configuration...")
    save_training_config(config)
    
    print("Training completed successfully!")
    
    # Print final metrics
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    print(f"\nFinal Training Accuracy: {final_train_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")


def train_with_different_configs():
    
    configs = [
        {
            'name': 'Custom_CNN',
            'model_type': 'custom',
            'epochs': 30,
            'learning_rate': 0.001
        },
        {
            'name': 'VGG16_Transfer',
            'model_type': 'vgg16',
            'epochs': 20,
            'learning_rate': 0.0001
        },
        {
            'name': 'ResNet50_Transfer',
            'model_type': 'resnet50',
            'epochs': 20,
            'learning_rate': 0.0001
        }
    ]
    
    results = {}
    
    for config in configs:
        print(f"\nTraining {config['name']}...")
        
        # Load data
        data_info = load_and_prepare_data(
            data_path='../data/processed',
            batch_size=32
        )
        
        # Create model
        model = create_model(
            model_type=config['model_type'],
            input_shape=(224, 224, 3),
            num_classes=5,
            learning_rate=config['learning_rate']
        )
        
        # Train model
        history = train_model(
            model=model,
            train_generator=data_info['train_generator'],
            val_generator=data_info['val_generator'],
            epochs=config['epochs'],
            model_save_path=f"models/waste_classifier_{config['name']}.h5"
        )
        
        # Store results
        results[config['name']] = {
            'final_train_acc': history.history['accuracy'][-1],
            'final_val_acc': history.history['val_accuracy'][-1],
            'best_val_acc': max(history.history['val_accuracy']),
            'epochs_trained': len(history.history['accuracy'])
        }
        
        print(f"{config['name']} - Final Val Acc: {results[config['name']]['final_val_acc']:.4f}, Best Val Acc: {results[config['name']]['best_val_acc']:.4f}")
    
    # Print comparison
    print("\nModel Comparison:")
    print("-" * 60)
    print(f"{'Model':<20} {'Final Val Acc':<15} {'Best Val Acc':<15}")
    print("-" * 60)
    for name, result in results.items():
        print(f"{name:<20} {result['final_val_acc']:<15.4f} {result['best_val_acc']:<15.4f}")
    
    return results


if __name__ == "__main__":
    main()
    
    # train_with_different_configs()