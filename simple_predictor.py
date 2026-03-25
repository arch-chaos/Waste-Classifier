import tkinter as tk
from tkinter import filedialog, messagebox, Scrollbar
from PIL import Image, ImageTk
import os
import sys
from datetime import datetime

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
        self.root.title("🗑️ Smart Waste Classifier")
        self.root.geometry("1200x800")
        
        # Professional light color scheme - define FIRST
        self.colors = {
            'bg_primary': '#f8f9fa',        # Light gray background
            'bg_secondary': '#e9ecef',      # Slightly darker gray
            'bg_card': '#ffffff',           # Pure white cards
            'accent_primary': '#4a90e2',    # Professional blue
            'accent_secondary': '#50c878',  # Emerald green
            'text_primary': '#2c3e50',      # Dark slate text
            'text_secondary': '#6c757d',    # Gray text
            'success': '#28a745',           # Green success
            'warning': '#ffc107',           # Amber warning
            'error': '#dc3545',             # Red error
            'shadow': 'rgba(0,0,0,0.1)'     # Subtle shadow
        }
        
        self.root.configure(bg=self.colors['bg_primary'])
        
        # Initialize predictor
        self.predictor = None
        self.current_image = None
        self.current_image_path = None
        self.is_processing = False
        
        self.setup_ui()
        self.load_model()
    
    def setup_ui(self):
        # Create main container
        main_container = tk.Frame(self.root, bg=self.colors['bg_primary'])
        main_container.pack(fill='both', expand=True)
        
        # Create canvas and scrollbar
        self.canvas = tk.Canvas(main_container, bg=self.colors['bg_primary'], highlightthickness=0)
        scrollbar = Scrollbar(main_container, orient="vertical", command=self.canvas.yview,
                             bg=self.colors['bg_primary'])
        self.scrollable_frame = tk.Frame(self.canvas, bg=self.colors['bg_primary'])
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Bind mousewheel
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
        # HEADER SECTION
        header_frame = tk.Frame(self.scrollable_frame, bg=self.colors['bg_primary'])
        header_frame.pack(fill='x', padx=50, pady=(30, 20))
        
        # Title card with rounded corners effect
        title_container = tk.Frame(header_frame, bg=self.colors['bg_card'], relief='raised', bd=1)
        title_container.pack(fill='x', pady=(0, 10))
        
        title_label = tk.Label(
            title_container,
            text="🗑️ SMART WASTE CLASSIFIER",
            font=("Segoe UI", 26, "bold"),
            bg=self.colors['bg_card'],
            fg=self.colors['accent_primary']
        )
        title_label.pack(pady=18)
        
        subtitle_label = tk.Label(
            title_container,
            text="AI-Powered Waste Classification System | Deep Learning Model",
            font=("Segoe UI", 11),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        subtitle_label.pack(pady=(0, 15))
        
        # Status bar with rounded effect
        status_frame = tk.Frame(header_frame, bg=self.colors['bg_card'], relief='raised', bd=1)
        status_frame.pack(fill='x', pady=(5, 0))
        
        self.status_indicator = tk.Canvas(
            status_frame, 
            width=12, 
            height=12, 
            bg=self.colors['bg_card'], 
            highlightthickness=0
        )
        self.status_indicator.pack(side='left', padx=(15, 10), pady=15)
        self.status_indicator.create_oval(2, 2, 10, 10, fill=self.colors['warning'], outline='')
        
        self.status_label = tk.Label(
            status_frame,
            text="Initializing model...",
            font=("Segoe UI", 11),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        self.status_label.pack(side='left', padx=(0, 15), pady=15)
        
        # DateTime display
        self.datetime_label = tk.Label(
            status_frame,
            text=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            font=("Segoe UI", 10),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        self.datetime_label.pack(side='right', padx=15, pady=15)
        
        # CONTENT AREA - Two columns
        content_frame = tk.Frame(self.scrollable_frame, bg=self.colors['bg_primary'])
        content_frame.pack(fill='both', expand=True, padx=40, pady=20)
        
        left_column = tk.Frame(content_frame, bg=self.colors['bg_primary'])
        left_column.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        right_column = tk.Frame(content_frame, bg=self.colors['bg_primary'])
        right_column.pack(side='right', fill='both', expand=True, padx=(10, 0))
        
        # LEFT COLUMN - Image Section
        self.create_image_section(left_column)
        
        # RIGHT COLUMN - Results Section
        self.create_results_section(right_column)
        
        # FOOTER
        self.create_footer()
    
    def create_image_section(self, parent):
        """Create image upload and display section"""
        # Card with rounded corners effect
        card_frame = tk.Frame(parent, bg=self.colors['bg_card'], relief='raised', bd=1)
        card_frame.pack(fill='both', expand=True, pady=(0, 20))
        
        # Section title
        section_title = tk.Label(
            card_frame,
            text="📷 IMAGE INPUT",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['bg_card'],
            fg=self.colors['accent_primary']
        )
        section_title.pack(pady=(18, 15))
        
        # Image display area with rounded border
        self.image_container = tk.Frame(card_frame, bg=self.colors['bg_secondary'])
        self.image_container.pack(padx=30, pady=10, fill='both', expand=True)
        
        # Placeholder
        self.image_placeholder = tk.Label(
            self.image_container,
            text="📁\n\nNo Image Selected\n\nClick 'Upload Image' to select a waste image",
            font=("Segoe UI", 14),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_secondary'],
            justify='center'
        )
        self.image_placeholder.pack(expand=True)
        
        # Upload button with rounded corners effect (using larger border radius simulation)
        self.upload_btn = tk.Button(
            card_frame,
            text="⬆️ UPLOAD IMAGE",
            font=("Segoe UI", 13, "bold"),
            bg=self.colors['accent_primary'],
            fg='#ffffff',
            relief='raised',
            bd=3,
            cursor='hand2',
            padx=30,
            pady=15,
            command=self.upload_image,
            state='disabled',
            activebackground='#357abd',
            activeforeground='#ffffff'
        )
        self.upload_btn.pack(pady=20)
        
        # Bind hover effects
        def on_enter(e):
            e.widget.config(bg='#357abd')
        
        def on_leave(e):
            e.widget.config(bg=self.colors['accent_primary'])
        
        self.upload_btn.bind('<Enter>', on_enter)
        self.upload_btn.bind('<Leave>', on_leave)
        
        # Image info label
        self.image_info_label = tk.Label(
            card_frame,
            text="",
            font=("Segoe UI", 10),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        self.image_info_label.pack(pady=(0, 20))
    
    def create_results_section(self, parent):
        """Create results and statistics section"""
        # Result Card with rounded corners
        result_card = tk.Frame(parent, bg=self.colors['bg_card'], relief='raised', bd=1)
        result_card.pack(fill='both', expand=True, pady=(0, 20))
        
        # Section title
        section_title = tk.Label(
            result_card,
            text="🎯 PREDICTION RESULTS",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['bg_card'],
            fg=self.colors['accent_primary']
        )
        section_title.pack(pady=(18, 15))
        
        # Main prediction result
        self.prediction_result_label = tk.Label(
            result_card,
            text="Awaiting prediction...",
            font=("Segoe UI", 16, "bold"),
            bg=self.colors['bg_card'],
            fg=self.colors['text_primary']
        )
        self.prediction_result_label.pack(pady=15)
        
        # Confidence score
        self.confidence_label = tk.Label(
            result_card,
            text="",
            font=("Segoe UI", 14),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        self.confidence_label.pack(pady=(0, 20))
        
        # Progress bar container with rounded effect
        progress_container = tk.Frame(result_card, bg=self.colors['bg_secondary'])
        progress_container.pack(padx=40, pady=10, fill='x')
        
        self.confidence_bar = tk.Canvas(
            progress_container,
            height=24,
            bg=self.colors['bg_secondary'],
            highlightthickness=0
        )
        self.confidence_bar.pack(fill='x')
        
        # Draw rounded progress bar background
        self.confidence_bar_bg = self.create_round_rectangle(
            0, 2, 400, 22, radius=10,
            fill='#d1d8e0',
            outline=''
        )
        
        # Draw rounded progress bar fill
        self.confidence_bar_fill = self.create_round_rectangle(
            0, 2, 0, 22, radius=10,
            fill=self.colors['success'],
            outline=''
        )
        
        # Confidence percentage text
        self.confidence_percent_label = tk.Label(
            progress_container,
            text="0%",
            font=("Segoe UI", 11, "bold"),
            bg=self.colors['bg_secondary'],
            fg=self.colors['text_primary']
        )
        self.confidence_percent_label.pack(pady=(5, 0))
        
        # Probabilities card with rounded corners
        probs_card = tk.Frame(result_card, bg=self.colors['bg_card'])
        probs_card.pack(fill='both', expand=True, pady=(20, 20))
        
        probs_title = tk.Label(
            probs_card,
            text="📊 CATEGORY BREAKDOWN",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['bg_card'],
            fg=self.colors['accent_primary']
        )
        probs_title.pack(pady=(18, 15))
        
        # Probabilities list
        self.probs_list_frame = tk.Frame(probs_card, bg=self.colors['bg_card'])
        self.probs_list_frame.pack(padx=30, pady=10, fill='both', expand=True)
        
        # Initial placeholder
        self.probs_placeholder = tk.Label(
            self.probs_list_frame,
            text="No prediction data available",
            font=("Segoe UI", 11),
            bg=self.colors['bg_card'],
            fg=self.colors['text_secondary']
        )
        self.probs_placeholder.pack(pady=30)
    
    def create_footer(self):
        """Create footer section"""
        footer_frame = tk.Frame(self.scrollable_frame, bg=self.colors['bg_primary'])
        footer_frame.pack(fill='x', padx=50, pady=(20, 30))
        
        # Info text with subtle styling
        info_label = tk.Label(
            footer_frame,
            text="Categories: Glass • Metal • Organic • Paper • Plastic",
            font=("Segoe UI", 10),
            bg=self.colors['bg_primary'],
            fg=self.colors['text_secondary']
        )
        info_label.pack()
        
        # Credits with subtle styling
        credits_label = tk.Label(
            footer_frame,
            text="Powered by Deep Learning | Convolutional Neural Network",
            font=("Segoe UI", 9, "italic"),
            bg=self.colors['bg_primary'],
            fg=self.colors['text_secondary']
        )
        credits_label.pack(pady=(5, 0))
    
    def load_model(self):
        try:
            model_path = 'models/waste_classifier.h5'
            if not os.path.exists(model_path):
                self.update_status("❌ Model not found! Please train first.", "error")
                messagebox.showerror(
                    "Model Error", 
                    "Model file not found! Please run training first."
                )
                return False
            
            self.predictor = WastePredictor(model_path)
            self.update_status("✅ Model loaded successfully!", "success")
            self.upload_btn.config(state='normal')
            
            # Animate status indicator
            self.animate_status_indicator(self.colors['success'])
            return True
            
        except Exception as e:
            self.update_status(f"❌ Error: {str(e)}", "error")
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            return False
    
    def update_status(self, text, status_type="info"):
        """Update status bar with color coding"""
        self.status_label.config(text=text)
        
        color_map = {
            'success': self.colors['success'],
            'error': self.colors['error'],
            'warning': self.colors['warning'],
            'info': self.colors['accent_secondary']
        }
        
        indicator_color = color_map.get(status_type, self.colors['accent_secondary'])
        self.animate_status_indicator(indicator_color)
    
    def animate_status_indicator(self, target_color):
        """Animate status indicator color change"""
        self.status_indicator.delete("all")
        self.status_indicator.create_oval(1, 1, 11, 11, fill=target_color, outline='')
        self.status_indicator.create_oval(3, 3, 9, 9, fill='#ffffff', outline='')
    
    def on_button_hover(self, event, color):
        """Handle button hover effects"""
        event.widget.config(bg=color)
    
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
            # Load image
            image = Image.open(image_path)
            
            # Get original dimensions
            orig_width, orig_height = image.size
            
            # Calculate aspect ratio and resize
            max_size = (500, 400)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            
            # Clear previous content
            for widget in self.image_container.winfo_children():
                widget.destroy()
            
            # Create image label with border
            img_frame = tk.Frame(self.image_container, bg=self.colors['bg_primary'], relief='solid', bd=2)
            img_frame.pack(expand=True)
            
            img_label = tk.Label(img_frame, image=photo, bg=self.colors['bg_primary'])
            img_label.image = photo
            img_label.pack()
            
            # Image info
            file_name = os.path.basename(image_path)
            file_size = os.path.getsize(image_path) / 1024  # KB
            
            info_text = f"📄 {file_name} | {orig_width}×{orig_height}px | {file_size:.1f}KB"
            self.image_info_label.config(text=info_text)
            
            # Store reference
            self.current_image = photo
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}")
    
    def make_prediction(self, image_path):
        if not self.predictor:
            messagebox.showerror("Error", "Model not loaded!")
            return
        
        if self.is_processing:
            return
        
        self.is_processing = True
        self.update_status("⏳ Processing...", "info")
        
        # Show loading animation
        self.show_loading_animation()
        
        try:
            # Make prediction
            pred_idx, pred_class, confidence = self.predictor.predict_single_image(image_path)
            
            # Update results with animation
            self.update_prediction_results(pred_class, confidence)
            
            # Get and display all probabilities
            probs = self.predictor.get_prediction_probabilities(image_path)
            self.update_probability_breakdown(probs)
            
            self.update_status("✅ Prediction complete!", "success")
            
        except Exception as e:
            self.update_status(f"❌ Error: {str(e)}", "error")
            messagebox.showerror("Prediction Error", f"Failed to make prediction: {str(e)}")
        finally:
            self.is_processing = False
    
    def show_loading_animation(self):
        """Show loading animation"""
        self.prediction_result_label.config(text="⏳ Analyzing image...", fg=self.colors['accent_secondary'])
        self.confidence_label.config(text="")
        self.animate_progress_bar(0)
    
    def update_prediction_results(self, pred_class, confidence):
        """Update prediction results with animation"""
        # Update main result
        result_text = f"🎯 Predicted: {pred_class.upper()}"
        self.prediction_result_label.config(text=result_text, fg=self.colors['success'])
        
        # Update confidence
        confidence_text = f"Confidence Score: {confidence:.4f}"
        self.confidence_label.config(text=confidence_text)
        
        # Animate progress bar
        self.animate_progress_bar(confidence * 100)
    
    def animate_progress_bar(self, percentage):
        """Animate confidence progress bar"""
        percentage = min(100, max(0, percentage))
        
        # Clear previous fill
        self.confidence_bar.coords(self.confidence_bar_fill, 0, 2, 0, 22)
        
        # Animate fill
        target_width = percentage * 4  # Scale to canvas width
        current_width = 0
        
        def animate():
            nonlocal current_width
            if current_width < target_width:
                current_width += target_width / 20
                # Update rounded rectangle coordinates
                x1, y1 = 0, 2
                x2, y2 = current_width, 22
                radius = 10
                
                points = [
                    x1+radius, y1,
                    x2-radius, y1,
                    x2, y1,
                    x2, y1+radius,
                    x2, y2-radius,
                    x2, y2,
                    x2-radius, y2,
                    x1+radius, y2,
                    x1, y2,
                    x1, y2-radius,
                    x1, y1+radius,
                    x1, y1
                ]
                self.confidence_bar.coords(self.confidence_bar_fill, *points)
                
                self.confidence_percent_label.config(text=f"{current_width/4:.1f}%")
                self.confidence_bar.after(30, animate)
        
        animate()
        
        # Color code based on confidence
        if percentage >= 80:
            bar_color = self.colors['success']
        elif percentage >= 60:
            bar_color = self.colors['accent_secondary']
        else:
            bar_color = self.colors['warning']
        
        self.confidence_bar.itemconfig(self.confidence_bar_fill, fill=bar_color)
    
    def update_probability_breakdown(self, probs):
        """Update probability breakdown display"""
        # Remove placeholder
        self.probs_placeholder.destroy()
        
        # Clear existing items
        for widget in self.probs_list_frame.winfo_children():
            widget.destroy()
        
        # Sort probabilities
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        
        # Create category icons
        category_icons = {
            'glass': '🥃',
            'metal': '🔩',
            'organic': '🍂',
            'paper': '📄',
            'plastic': '🥤'
        }
        
        # Display each probability with bar
        for idx, (category, prob) in enumerate(sorted_probs):
            row_frame = tk.Frame(self.probs_list_frame, bg=self.colors['bg_card'])
            row_frame.pack(fill='x', pady=5)
            
            # Category label
            icon = category_icons.get(category.lower(), '📌')
            cat_label = tk.Label(
                row_frame,
                text=f"{icon} {category.capitalize()}",
                font=("Segoe UI", 11, "bold"),
                bg=self.colors['bg_card'],
                fg=self.colors['text_primary'],
                width=15,
                anchor='w'
            )
            cat_label.pack(side='left', padx=(10, 10))
            
            # Progress bar with rounded corners
            bar_canvas = tk.Canvas(
                row_frame,
                height=20,
                bg=self.colors['bg_secondary'],
                highlightthickness=0
            )
            bar_canvas.pack(side='left', fill='x', expand=True, padx=10)
            
            # Bar background (rounded)
            bar_bg_coords = [
                10, 2, 290, 2, 300, 2, 300, 10, 300, 18, 290, 18,
                10, 18, 2, 18, 2, 10, 2, 2
            ]
            bar_bg = bar_canvas.create_polygon(bar_bg_coords, fill='#d1d8e0', outline='', smooth=True)
            
            # Bar fill (rounded) - will be updated
            bar_width = prob * 290
            bar_fill_coords = [
                10, 2, int(10+bar_width)-10, 2, int(10+bar_width), 2,
                int(10+bar_width), 10, int(10+bar_width), 18,
                int(10+bar_width)-10, 18, 10, 18, 2, 18, 2, 10, 2, 2
            ]
            bar_fill = bar_canvas.create_polygon(bar_fill_coords, fill=self.colors['accent_primary'], outline='', smooth=True)
            
            # Percentage text
            pct_label = tk.Label(
                row_frame,
                text=f"{prob*100:.1f}%",
                font=("Segoe UI", 10, "bold"),
                bg=self.colors['bg_card'],
                fg=self.colors['text_primary'],
                width=6,
                anchor='e'
            )
            pct_label.pack(side='right', padx=(0, 10))
    
    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    def create_round_rectangle(self, x1, y1, x2, y2, radius=25, **kwargs):
        """Create a rounded rectangle on canvas"""
        points = [
            x1+radius, y1,
            x2-radius, y1,
            x2, y1,
            x2, y1+radius,
            x2, y2-radius,
            x2, y2,
            x2-radius, y2,
            x1+radius, y2,
            x1, y2,
            x1, y2-radius,
            x1, y1+radius,
            x1, y1
        ]
        return self.confidence_bar.create_polygon(points, **kwargs, smooth=True)

def main():
    root = tk.Tk()
    app = WasteClassifierGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()