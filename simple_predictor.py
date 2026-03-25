import tkinter as tk
from tkinter import filedialog, messagebox, Scrollbar
from PIL import Image, ImageTk
import os
import sys

# Add src to path in multiple ways to handle different execution contexts
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# Add both current directory and parent directory to Python path
paths_to_add = [current_dir, parent_dir, os.path.join(current_dir, 'src'), os.path.join(parent_dir, 'src')]
for path in paths_to_add:
    if path not in sys.path:
        sys.path.insert(0, path)

try:
    from src.predict import WastePredictor
except ImportError:
    # If direct import fails, try alternative import paths
    import importlib.util
    predict_module_path = os.path.join(current_dir, 'src', 'predict.py')
    if os.path.exists(predict_module_path):
        spec = importlib.util.spec_from_file_location("predict", predict_module_path)
        predict_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(predict_module)
        WastePredictor = predict_module.WastePredictor
    else:
        raise ImportError("Could not import WastePredictor from src.predict")

class WasteClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Waste Classifier - Easy to Use")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Initialize predictor
        self.predictor = None
        self.current_image = None
        self.current_image_path = None
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        # Create main frame with scrollbar
        main_frame = tk.Frame(self.root, bg='#f0f0f0')
        main_frame.pack(fill='both', expand=True)
        
        # Create canvas and scrollbar
        self.canvas = tk.Canvas(main_frame, bg='#f0f0f0')
        scrollbar = Scrollbar(main_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg='#f0f0f0')
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas and scrollbar
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel to canvas
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
        # Title
        title_label = tk.Label(
            self.scrollable_frame, 
            text="🗑️ Waste Classifier", 
            font=("Arial", 24, "bold"),
            bg='#f0f0f0',
            fg='#2c3e50'
        )
        title_label.pack(pady=20)
        
        # Instructions
        instruction_label = tk.Label(
            self.scrollable_frame,
            text="Upload an image of waste to classify it into categories",
            font=("Arial", 12),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        instruction_label.pack(pady=5)
        
        # Model status frame
        status_frame = tk.Frame(self.scrollable_frame, bg='#f0f0f0')
        status_frame.pack(pady=10)
        
        self.status_label = tk.Label(
            status_frame,
            text="Loading model...",
            font=("Arial", 10),
            bg='#f0f0f0',
            fg='#e74c3c'
        )
        self.status_label.pack()
        
        # Upload button
        self.upload_btn = tk.Button(
            self.scrollable_frame,
            text="📁 Select Image",
            font=("Arial", 14, "bold"),
            bg='#3498db',
            fg='white',
            padx=20,
            pady=10,
            command=self.upload_image,
            state='disabled'
        )
        self.upload_btn.pack(pady=20)
        
        # Image display frame
        self.image_frame = tk.Frame(self.scrollable_frame, bg='white', relief='sunken', bd=2)
        self.image_frame.pack(pady=10, padx=50, fill='both', expand=True)
        
        self.image_label = tk.Label(
            self.image_frame,
            text="No image selected",
            bg='white',
            font=("Arial", 12)
        )
        self.image_label.pack(expand=True)
        
        # Results frame
        self.results_frame = tk.Frame(self.scrollable_frame, bg='#f0f0f0')
        self.results_frame.pack(pady=20, padx=50, fill='x')
        
        self.result_label = tk.Label(
            self.results_frame,
            text="",
            font=("Arial", 16, "bold"),
            bg='#f0f0f0',
            fg='#27ae60'
        )
        self.result_label.pack()
        
        self.confidence_label = tk.Label(
            self.results_frame,
            text="",
            font=("Arial", 12),
            bg='#f0f0f0',
            fg='#7f8c8d'
        )
        self.confidence_label.pack()
        
        # All probabilities
        self.probabilities_label = tk.Label(
            self.results_frame,
            text="",
            font=("Arial", 10),
            bg='#f0f0f0',
            fg='#34495e',
            justify='left'
        )
        self.probabilities_label.pack(pady=10)
        
        # Add some padding at the bottom
        tk.Label(self.scrollable_frame, text="", bg='#f0f0f0').pack(pady=20)
    
    def load_model(self):
        try:
            model_path = 'models/waste_classifier.h5'
            if not os.path.exists(model_path):
                self.status_label.config(
                    text="❌ Model not found. Please train the model first!",
                    fg='#e74c3c'
                )
                messagebox.showerror(
                    "Model Error", 
                    "Model file not found! Please run training first."
                )
                return False
            
            self.predictor = WastePredictor(model_path)
            self.status_label.config(
                text="✅ Model loaded successfully!",
                fg='#27ae60'
            )
            self.upload_btn.config(state='normal')
            return True
            
        except Exception as e:
            self.status_label.config(
                text=f"❌ Error loading model: {str(e)}",
                fg='#e74c3c'
            )
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            return False
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Waste Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.make_prediction(file_path)
    
    def display_image(self, image_path):
        try:
            # Load and resize image
            image = Image.open(image_path)
            image = image.resize((300, 300), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            
            # Clear previous image
            for widget in self.image_frame.winfo_children():
                widget.destroy()
            
            # Display new image
            img_label = tk.Label(self.image_frame, image=photo, bg='white')
            img_label.image = photo  # Keep reference
            img_label.pack(pady=10)
            
            # Add image name
            file_name = os.path.basename(image_path)
            name_label = tk.Label(
                self.image_frame,
                text=f"Selected: {file_name}",
                bg='white',
                font=("Arial", 10)
            )
            name_label.pack()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def make_prediction(self, image_path):
        if not self.predictor:
            messagebox.showerror("Error", "Model not loaded!")
            return
        
        try:
            # Make prediction
            pred_idx, pred_class, confidence = self.predictor.predict_single_image(image_path)
            
            # Display main result
            self.result_label.config(
                text=f"🗑️ Predicted Category: {pred_class.upper()}",
                fg='#27ae60'
            )
            
            self.confidence_label.config(
                text=f"Confidence: {confidence:.2%}"
            )
            
            # Display all probabilities
            probs = self.predictor.get_prediction_probabilities(image_path)
            prob_text = "All Categories:\n"
            for class_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                prob_text += f"  {class_name.capitalize()}: {prob:.2%}\n"
            
            self.probabilities_label.config(text=prob_text)
            
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Failed to make prediction: {str(e)}")
    
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")

def main():
    root = tk.Tk()
    app = WasteClassifierGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()