import os
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_loader import load_and_prepare_data
from src.model import create_model
from src.train import train_model, plot_training_history
from src.evaluation import evaluate_model
from src.predict import WastePredictor


def main():
    parser = argparse.ArgumentParser(description='Waste Classification System')
    parser.add_argument('--mode', type=str, default='train', 
                        choices=['train', 'evaluate', 'predict', 'full_pipeline'],
                        help='Mode to run: train, evaluate, predict, or full_pipeline')
    parser.add_argument('--data_path', type=str, default=os.path.join(script_dir, 'data', 'processed'),
                        help='Path to the processed data (default: data/processed relative to script)')
    parser.add_argument('--model_path', type=str, default=os.path.join(script_dir, 'models', 'waste_classifier.h5'),
                        help='Path to the saved model (default: models/waste_classifier.h5 relative to script)')
    parser.add_argument('--image_path', type=str, help='Path to image for prediction')
    parser.add_argument('--model_type', type=str, default='vgg16',
                        choices=['custom', 'vgg16', 'resnet50', 'mobilenetv2', 'advanced'],
                        help='Type of model to use')
    
    args = parser.parse_args()
    
    print("Waste Classification System")
    print("="*50)
    
    if args.mode == 'train':
        print("Training Mode Selected")
        run_training_pipeline(args)
    
    elif args.mode == 'evaluate':
        print("Evaluation Mode Selected")
        run_evaluation(args)
    
    elif args.mode == 'predict':
        print("Prediction Mode Selected")
        run_prediction(args)
    
    elif args.mode == 'full_pipeline':
        print("Full Pipeline Mode Selected")
        run_full_pipeline(args)


def run_training_pipeline(args):
    print("\n1. Loading and preparing data...")
    data_info = load_and_prepare_data(
        data_path=args.data_path,
        img_size=(224, 224),
        batch_size=32
    )
    
    print("\\n2. Creating model...")
    model = create_model(
        model_type=args.model_type,
        input_shape=(224, 224, 3),
        num_classes=data_info['num_classes'],
        learning_rate=0.001
    )
    
    print(f"\\n3. Starting training ({args.model_type} model)...")
    history = train_model(
        model=model,
        train_generator=data_info['train_generator'],
        val_generator=data_info['val_generator'],
        epochs=30,  # Reduced for demo purposes
        model_save_path=args.model_path
    )
    
    print("\\n4. Plotting training history...")
    plot_training_history(history)
    
    print("\\nTraining completed successfully!")


def run_evaluation(args):
    if not os.path.exists(args.model_path):
        print(f"Error: Model not found at {args.model_path}")
        return
    
    print(f"\\n1. Loading model from {args.model_path}...")
    from tensorflow.keras.models import load_model
    model = load_model(args.model_path)
    
    print("\n2. Loading test data...")
    print("Please provide test data to evaluate the model.")
    

def run_prediction(args):
    if not args.image_path:
        print("Error: Please provide an image path for prediction using --image_path")
        return
    
    if not os.path.exists(args.image_path):
        print(f"Error: Image not found at {args.image_path}")
        return
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model not found at {args.model_path}")
        return
    
    print(f"\\n1. Loading model from {args.model_path}...")
    predictor = WastePredictor(args.model_path)
    
    print(f"\\n2. Making prediction on {args.image_path}...")
    pred_idx, pred_class, confidence = predictor.predict_single_image(args.image_path)
    
    print(f"\\nResult: {pred_class}")
    print(f"Confidence: {confidence:.4f}")
    
    # Show all probabilities
    probs = predictor.get_prediction_probabilities(args.image_path)
    print("\\nAll class probabilities:")
    for class_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"  {class_name}: {prob:.4f}")


def run_full_pipeline(args):
    print("Running full pipeline: Train -> Evaluate -> Predict")
    
    # Train the model
    run_training_pipeline(args)
    
    print("\\n" + "="*50)
    print("Moving to evaluation phase...")
    
    # Evaluate the model (this would need test data)
    run_evaluation(args)
    
    print("\\n" + "="*50)
    print("Pipeline completed!")


if __name__ == "__main__":
    main()