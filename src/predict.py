import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt
from data_loader import WasteDataLoader
import argparse
import sys


class WastePredictor:
    
    def __init__(self, model_path, class_names=['glass', 'metal', 'paper', 'plastic', 'organic']):
        self.model_path = model_path
        self.class_names = class_names
        self.model = None
        self.load_trained_model()
        
    def load_trained_model(self):
        if os.path.exists(self.model_path):
            self.model = load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        else:
            print(f"Error: Model file {self.model_path} not found")
            sys.exit(1)
    
    def preprocess_single_image(self, image_path, img_size=(224, 224)):
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Resize image
        img = cv2.resize(img, img_size)
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize pixel values
        img = img.astype('float32') / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def predict_single_image(self, image_path):
        # Preprocess the image
        processed_img = self.preprocess_single_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(processed_img)
        
        # Get the predicted class and confidence
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class_name = self.class_names[predicted_class_idx]
        confidence_score = predictions[0][predicted_class_idx]
        
        return predicted_class_idx, predicted_class_name, confidence_score
    
    def predict_batch(self, image_paths):
        results = []
        for img_path in image_paths:
            _, pred_class, confidence = self.predict_single_image(img_path)
            results.append((pred_class, confidence))
        
        return results
    
    def predict_from_camera(self):
        print("Starting camera for real-time prediction...")
        print("Press 'q' to quit")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera")
                break
            
            # Display the frame
            display_frame = frame.copy()
            
            # Preprocess frame for prediction
            img_for_prediction = cv2.resize(frame, (224, 224))
            img_for_prediction = cv2.cvtColor(img_for_prediction, cv2.COLOR_BGR2RGB)
            img_for_prediction = img_for_prediction.astype('float32') / 255.0
            img_for_prediction = np.expand_dims(img_for_prediction, axis=0)
            
            # Make prediction
            try:
                predictions = self.model.predict(img_for_prediction)
                predicted_class_idx = np.argmax(predictions[0])
                predicted_class_name = self.class_names[predicted_class_idx]
                confidence_score = predictions[0][predicted_class_idx]
                
                # Display prediction on frame
                cv2.putText(display_frame, 
                           f'Prediction: {predicted_class_name}', 
                           (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 
                           1, 
                           (0, 255, 0), 
                           2)
                
                cv2.putText(display_frame, 
                           f'Confidence: {confidence_score:.2f}', 
                           (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 
                           1, 
                           (0, 255, 0), 
                           2)
            except Exception as e:
                print(f"Prediction error: {e}")
            
            # Show the frame
            cv2.imshow('Waste Classification - Press q to quit', display_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        print("Camera closed.")
    
    def visualize_prediction(self, image_path):
        # Load and display the image
        img = Image.open(image_path)
        
        # Make prediction
        pred_idx, pred_class, confidence = self.predict_single_image(image_path)
        
        # Create plot
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.title(f'Predicted: {pred_class}\nConfidence: {confidence:.3f}')
        plt.axis('off')
        plt.show()
    
    def get_prediction_probabilities(self, image_path):
        processed_img = self.preprocess_single_image(image_path)
        predictions = self.model.predict(processed_img)[0]
        
        prob_dict = {}
        for i, class_name in enumerate(self.class_names):
            prob_dict[class_name] = float(predictions[i])
        
        return prob_dict


def main():
    parser = argparse.ArgumentParser(description='Waste Classification Predictor')
    parser.add_argument('--model_path', type=str, default='models/waste_classifier.h5',
                        help='Path to the trained model')
    parser.add_argument('--image_path', type=str, help='Path to image for prediction')
    parser.add_argument('--camera', action='store_true', 
                        help='Use camera for real-time prediction')
    parser.add_argument('--batch_predict', nargs='+', 
                        help='Multiple image paths for batch prediction')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize the prediction')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = WastePredictor(args.model_path)
    
    if args.camera:
        # Run real-time camera prediction
        predictor.predict_from_camera()
    
    elif args.image_path:
        # Single image prediction
        if args.visualize:
            predictor.visualize_prediction(args.image_path)
        
        pred_idx, pred_class, confidence = predictor.predict_single_image(args.image_path)
        print(f"Predicted Class: {pred_class}")
        print(f"Confidence: {confidence:.4f}")
        
        # Show all probabilities
        probs = predictor.get_prediction_probabilities(args.image_path)
        print("\nAll class probabilities:")
        for class_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            print(f"  {class_name}: {prob:.4f}")
    
    elif args.batch_predict:
        # Batch prediction
        results = predictor.predict_batch(args.batch_predict)
        print("Batch Prediction Results:")
        for i, (pred_class, confidence) in enumerate(results):
            print(f"  Image {i+1}: {pred_class} (confidence: {confidence:.4f})")
    
    else:
        # Default demo
        print("Waste Classification Predictor")
        print("Options:")
        print("  --image_path PATH      : Predict a single image")
        print("  --camera              : Use camera for real-time prediction")
        print("  --batch_predict PATH1 PATH2 ... : Predict multiple images")
        print("  --visualize           : Visualize prediction (use with --image_path)")
        print("\nExample: python predict.py --image_path ../data/test/glass.jpg")
        print("Example: python predict.py --camera")


def create_simple_prediction_script():
    script_content = '''#!/usr/bin/env python3
"""
Simple prediction script for waste classification
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.predict import WastePredictor

def simple_predict(image_path, model_path='models/waste_classifier.h5'):
    predictor = WastePredictor(model_path)
    pred_idx, pred_class, confidence = predictor.predict_single_image(image_path)
    
    print(f"Waste Classification Result:")
    print(f"Image: {image_path}")
    print(f"Predicted Class: {pred_class}")
    print(f"Confidence: {confidence:.4f}")
    
    return pred_class, confidence

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python simple_predict.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    simple_predict(image_path)
'''
    
    with open('predict_single.py', 'w') as f:
        f.write(script_content)
    
    print("Created simple prediction script: predict_single.py")


def create_gui_interface():
    gui_content = '''import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.predict import WastePredictor

class WasteClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Waste Classification System")
        self.root.geometry("800x600")
        
        # Initialize predictor
        self.predictor = None
        self.current_image = None
        self.current_result = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Title
        title_label = tk.Label(self.root, text="Waste Classification System", font=("Arial", 18, "bold"))
        title_label.pack(pady=10)
        
        # Frame for image display
        self.image_frame = tk.Frame(self.root)
        self.image_frame.pack(pady=10)
        
        self.image_label = tk.Label(self.image_frame)
        self.image_label.pack()
        
        # Frame for controls
        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=10)
        
        # Load image button
        load_btn = tk.Button(control_frame, text="Load Image", command=self.load_image)
        load_btn.grid(row=0, column=0, padx=5)
        
        # Predict button
        predict_btn = tk.Button(control_frame, text="Classify Waste", command=self.predict_waste)
        predict_btn.grid(row=0, column=1, padx=5)
        
        # Result label
        self.result_label = tk.Label(self.root, text="Select an image to classify", 
                                     font=("Arial", 14), fg="blue")
        self.result_label.pack(pady=20)
        
        # Load model button
        load_model_btn = tk.Button(self.root, text="Load Model", command=self.load_model)
        load_model_btn.pack(pady=5)
    
    def load_model(self):
        model_path = filedialog.askopenfilename(
            title="Select Trained Model",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if model_path:
            try:
                self.predictor = WastePredictor(model_path)
                messagebox.showinfo("Success", "Model loaded successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load model: {str(e)}")
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                # Load and display image
                img = Image.open(file_path)
                img.thumbnail((400, 400))  # Resize for display
                self.current_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.current_image)
                
                # Store file path for prediction
                self.image_path = file_path
                self.result_label.config(text="Image loaded. Click 'Classify Waste' to analyze.", fg="black")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def predict_waste(self):
        if not hasattr(self, 'image_path'):
            messagebox.showwarning("Warning", "Please load an image first!")
            return
        
        if self.predictor is None:
            messagebox.showwarning("Warning", "Please load a model first!")
            return
        
        try:
            pred_idx, pred_class, confidence = self.predictor.predict_single_image(self.image_path)
            
            self.current_result = (pred_class, confidence)
            result_text = f"Predicted: {pred_class}\\nConfidence: {confidence:.3f}"
            self.result_label.config(text=result_text, fg="green")
            
            # Show probability breakdown
            probs = self.predictor.get_prediction_probabilities(self.image_path)
            prob_text = "\\n".join([f"{cls}: {prob:.3f}" for cls, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True)])
            messagebox.showinfo("Detailed Results", f"Top Prediction: {pred_class} ({confidence:.3f})\\n\\nAll Probabilities:\\n{prob_text}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed: {str(e)}")

def main():
    root = tk.Tk()
    app = WasteClassifierGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
'''
    
    with open('gui_predict.py', 'w') as f:
        f.write(gui_content)
    
    print("Created GUI prediction interface: gui_predict.py")


if __name__ == "__main__":
    main()
    
    # Create additional utility scripts
    create_simple_prediction_script()
    create_gui_interface()