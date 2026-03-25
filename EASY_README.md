# 🗑️ Waste Classifier - Easy to Use

## Quick Start Guide

### For Non-Technical Users:

1. **Double-click** on `run_classifier.bat` file
2. Wait for the window to open (it may take 10-20 seconds)
3. Click **"Select Image"** button
4. Choose a picture of waste from your computer
5. See the classification result instantly!

### What You'll See:

- 🖼️ **Image Preview**: Your selected image will be displayed
- 🏷️ **Main Result**: The predicted waste category (plastic, paper, glass, metal, organic)
- 💯 **Confidence**: How sure the system is about its prediction
- 📊 **All Categories**: Breakdown of probabilities for each type

### Requirements:
- Windows computer
- Python installed (comes with most systems)
- Trained model file (created automatically when you run training)

### Troubleshooting:

**If you see "Model not found" error:**
- Run the training first using: `python main.py --mode train`

**If the interface doesn't open:**
- Make sure you have Python installed
- Try running from command prompt: `python simple_predictor.py`

**If predictions seem wrong:**
- The model improves with more training
- Try clearer, well-lit photos of waste

---

*No command line knowledge needed - just click and classify!*