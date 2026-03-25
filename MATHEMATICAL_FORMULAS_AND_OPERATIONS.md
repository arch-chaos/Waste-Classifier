# Comprehensive Mathematical Formulas & Operations in Waste Classifier Project

## 1. IMAGE NORMALIZATION & PREPROCESSING

### 1.1 Pixel-wise Min-Max Normalization (0-1 Range)
**Formula:** $x_{normalized} = \frac{x - x_{min}}{x_{max} - x_{min}} = \frac{x}{255}$

**Code Implementation:**
```python
# From: src/data_loader.py (line 29-30)
def preprocess_images(self, images):
    images = images.astype('float32') / 255.0
    return images
```

**Where:**
- $x$ = original pixel value (0-255 for 8-bit images)
- Division by 255.0 converts to float32 and normalizes to [0, 1]
- Applied to all training, validation, and test images

### 1.2 Color Space Conversion (BGR to RGB)
**Formula:** RGB channels = Reverse(BGR channels)

**Code Implementation:**
```python
# From: src/data_loader.py (line 22-23)
img = cv2.imread(img_path)  # OpenCV reads as BGR
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB

# From: src/predict.py (line 32-33)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

### 1.3 Image Resizing
**Code Implementation:**
```python
# From: src/data_loader.py (line 21) and src/predict.py (line 28)
img = cv2.resize(img, self.img_size)  # Resize to (224, 224)

# From: utils/dataset_utils.py
img_resized = cv2.resize(img, target_size)  # Default target_size=(224, 224)
```

---

## 2. DATA AUGMENTATION TECHNIQUES

### 2.1 Image Data Augmentation Pipeline
**Code Implementation:**
```python
# From: src/data_loader.py (lines 35-50)
train_datagen = ImageDataGenerator(
    rescale=1./255,              # Rescale pixel values to [0, 1]
    rotation_range=20,           # Random rotation in [-20, 20] degrees
    width_shift_range=0.2,       # Random horizontal shift ±20%
    height_shift_range=0.2,      # Random vertical shift ±20%
    horizontal_flip=True,        # Random horizontal flip
    zoom_range=0.2,              # Random zoom [0.8, 1.2]
    shear_range=0.2,             # Random shear transform in [-0.2, 0.2]
    fill_mode='nearest'          # Fill newly created pixels with nearest neighbor
)

val_datagen = ImageDataGenerator(rescale=1./255)  # No augmentation for validation
```

**Augmentation Parameters Explanation:**
- **Rotation:** $\theta \in [-20°, 20°]$
- **Width Shift:** $\Delta x \in [-0.2 \times W, 0.2 \times W]$ where W = image width
- **Height Shift:** $\Delta y \in [-0.2 \times H, 0.2 \times H]$ where H = image height
- **Zoom:** Scale factor $s \in [0.8, 1.2]$
- **Shear:** Shear angle $\phi \in [-0.2, 0.2]$ radians

---

## 3. MODEL ARCHITECTURE LAYERS & OPERATIONS

### 3.1 Convolutional Layer (Conv2D)
**Mathematical Formula (2D Convolution):**
$$Y_{i,j} = \sum_{m=0}^{K_h-1} \sum_{n=0}^{K_w-1} X_{i+m,j+n} \times W_{m,n} + b$$

**Code Implementation (Custom CNN):**
```python
# From: src/model.py (lines 17-50)
layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape)
# Filters=32, Kernel size=3×3
# Each kernel learns feature extraction patterns

layers.Conv2D(64, (3, 3), activation='relu')
layers.Conv2D(128, (3, 3), activation='relu')
layers.Conv2D(256, (3, 3), activation='relu')
layers.Conv2D(512, (3, 3), activation='relu')
```

**Parameters:**
- Filters: 32, 64, 128, 256, 512 (increasing feature complexity)
- Kernel size: 3×3 (9 weights per filter)
- Stride: 1 (default)
- Padding: 'valid' (default)

### 3.2 Batch Normalization
**Mathematical Formula:**
$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$$
$$y_i = \gamma \hat{x}_i + \beta$$

**Where:**
- $\mu_B$ = mini-batch mean
- $\sigma_B^2$ = mini-batch variance
- $\epsilon$ = small constant for numerical stability (default: 1e-3)
- $\gamma$ = learnable scale parameter
- $\beta$ = learnable shift parameter

**Code Implementation:**
```python
# From: src/model.py (lines 19, 26, 33, 40, 47)
layers.BatchNormalization()  # Applied after each Conv2D and Dense layer

# In Advanced Model:
# From: src/model.py (lines 130-131, 162-163)
x = layers.BatchNormalization()(x)
```

### 3.3 Max Pooling Layer
**Mathematical Formula:**
$$Y_{i,j} = \max_{m,n \in \text{pool window}} X_{i+m,j+n}$$

**Code Implementation:**
```python
# From: src/model.py (lines 20, 27, 34, 41, 48)
layers.MaxPooling2D((2, 2))  # 2×2 pool window, stride=2
# Output spatial dimensions reduced by factor of 2 in both dimensions
```

### 3.4 Global Average Pooling
**Mathematical Formula:**
$$Y_c = \frac{1}{H \times W} \sum_{i=0}^{H-1} \sum_{j=0}^{W-1} X_{i,j,c}$$

**Code Implementation:**
```python
# From: src/model.py (lines 67, 111, 154)
layers.GlobalAveragePooling2D()
# Computes mean of each feature map across all spatial dimensions
```

### 3.5 Flatten Layer
**Mathematical Operation:**
$$\text{Flatten}(\mathbf{X}_{H \times W \times C}) \rightarrow \mathbf{x}_{H \times W \times C}$$

**Code Implementation:**
```python
# From: src/model.py (line 51)
layers.Flatten()  # Converts 3D feature maps to 1D vector
```

### 3.6 Dense (Fully Connected) Layer
**Mathematical Formula:**
$$\mathbf{y} = \mathbf{W} \mathbf{x} + \mathbf{b}$$

**Code Implementation:**
```python
# From: src/model.py (lines 52-55)
layers.Dense(512, activation='relu')     # 512 neurons
layers.Dense(256, activation='relu')     # 256 neurons
layers.Dense(self.num_classes, activation='softmax')  # 5 neurons (output classes)
```

### 3.7 Dropout (Regularization)
**Mathematical Formula:**
$$\mathbf{y} = \frac{\mathbf{x}}{p} \times \mathbf{m}$$

**Where:**
- $\mathbf{m}$ = binary mask with probability $p$ of being 1
- Probability of dropout: $1-p$

**Code Implementation:**
```python
# From: src/model.py (lines 52, 54, 56)
layers.Dropout(0.5)   # Drop 50% of neurons
layers.Dropout(0.3)   # Drop 30% of neurons
layers.Dropout(0.2)   # Drop 20% of neurons
```

---

## 4. ACTIVATION FUNCTIONS

### 4.1 ReLU (Rectified Linear Unit)
**Mathematical Formula:**
$$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{otherwise} \end{cases}$$

**Code Implementation:**
```python
# From: src/model.py (throughout)
layers.Conv2D(32, (3, 3), activation='relu')  # Used in all conv layers
layers.Dense(512, activation='relu')          # Used in dense layers
layers.Activation('relu')                     # Explicit activation in advanced model
```

### 4.2 Softmax (Output Activation)
**Mathematical Formula:**
$$\sigma(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}$$

**Where:**
- $K$ = number of classes (5: glass, metal, paper, plastic, organic)
- Output represents probability distribution

**Code Implementation:**
```python
# From: src/model.py (line 57, 94, 185)
layers.Dense(self.num_classes, activation='softmax')
# Converts logits to probability distribution [0, 1] summing to 1
```

### 4.3 Sigmoid Activation
**Mathematical Formula:**
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

**Code Implementation:**
```python
# From: src/model.py (line 139)
gap_dense = layers.Dense(filters, activation='sigmoid')(gap_dense)
# Used in attention mechanism for gate control
```

---

## 5. LOSS FUNCTIONS

### 5.1 Sparse Categorical Crossentropy
**Mathematical Formula:**
$$L = -\sum_{i=1}^{N} \log(p_{i,y_i})$$

**Where:**
- $N$ = batch size
- $p_{i,y_i}$ = predicted probability for true class $y_i$ of sample $i$
- Used when labels are integers (0, 1, 2, 3, 4)

**Code Implementation:**
```python
# From: src/model.py (line 93)
self.model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',  # For integer labels
    metrics=['accuracy']
)
```

**Loss Interpretation for Each Sample:**
$$L_i = -\log(p_{i,y_i})$$
- If prediction is correct (probability = 1.0): $L = -\log(1) = 0$
- If prediction is incorrect (probability = 0.1): $L = -\log(0.1) ≈ 2.3$

---

## 6. OPTIMIZERS & LEARNING RATE

### 6.1 Adam Optimizer
**Mathematical Formula:**
$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t$$
$$\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$$
$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}$$
$$\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

**Where:**
- $\mathbf{g}_t$ = gradient at step $t$
- $\beta_1$ = 0.9 (first moment exponential decay rate)
- $\beta_2$ = 0.999 (second moment exponential decay rate)
- $\alpha$ = learning rate
- $\epsilon$ = 1e-7 (small constant for numerical stability)

**Code Implementation:**
```python
# From: src/model.py (lines 89-91)
optimizer = Adam(learning_rate=learning_rate)
self.model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

**Configuration:**
```python
# From: src/train.py (line 96)
'learning_rate': 0.001  # Default learning rate
# From: src/train.py (line 155)
'learning_rate': 0.0001  # Reduced learning rate for transfer learning
```

---

## 7. LEARNING RATE SCHEDULING

### 7.1 ReduceLROnPlateau
**Logic:**
If validation loss doesn't improve for `patience` epochs, multiply learning rate by `factor`

**Mathematical Formula:**
$$\alpha_{new} = \alpha_{old} \times \text{factor} \quad \text{if no improvement for } k \text{ epochs}$$

**Code Implementation:**
```python
# From: src/train.py (lines 19-26)
ReduceLROnPlateau(
    monitor='val_loss',      # Monitor validation loss
    factor=0.2,              # Multiply learning rate by 0.2 (reduce to 20%)
    patience=5,              # Wait 5 epochs without improvement
    min_lr=1e-7,             # Don't go below 1e-7
    verbose=1
)
```

**Example:**
- Initial: $\alpha = 0.001$
- After 5 epochs no improvement: $\alpha = 0.001 \times 0.2 = 0.0002$
- After another 5 epochs no improvement: $\alpha = 0.0002 \times 0.2 = 0.00004$

---

## 8. EVALUATION METRICS & STATISTICAL CALCULATIONS

### 8.1 Accuracy
**Mathematical Formula:**
$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

**Code Implementation:**
```python
# From: src/evaluation.py (lines 9-10)
accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy: {metrics['overall_accuracy']:.4f}")
```

### 8.2 Precision (Per-Class)
**Mathematical Formula:**
$$\text{Precision}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c}$$

**Code Implementation:**
```python
# From: src/evaluation.py (lines 12-14)
precision = precision_score(y_true, y_pred, average='weighted')
precision_per_class = precision_score(y_true, y_pred, average=None)
print(f"Precision: {metrics['per_class_precision'][class_name]:.4f}")
```

### 8.3 Recall (Sensitivity)
**Mathematical Formula:**
$$\text{Recall}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}$$

**Code Implementation:**
```python
# From: src/evaluation.py (lines 15-17)
recall = recall_score(y_true, y_pred, average='weighted')
recall_per_class = recall_score(y_true, y_pred, average=None)
print(f"Recall: {metrics['per_class_recall'][class_name]:.4f}")
```

### 8.4 F1-Score (Harmonic Mean)
**Mathematical Formula:**
$$\text{F1}_c = 2 \times \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

**Code Implementation:**
```python
# From: src/evaluation.py (lines 18-20)
f1 = f1_score(y_true, y_pred, average='weighted')
f1_per_class = f1_score(y_true, y_pred, average=None)
print(f"F1-Score: {metrics['per_class_f1_score'][class_name]:.4f}")
```

### 8.5 Weighted Average Metrics
**Mathematical Formula:**
$$\text{Metric}_{weighted} = \sum_{c=1}^{K} \frac{n_c}{N} \times \text{Metric}_c$$

**Where:**
- $n_c$ = number of samples in class $c$
- $N$ = total number of samples
- $K$ = number of classes (5)

**Code Implementation:**
```python
# From: src/evaluation.py (lines 12, 15, 18)
precision_score(y_true, y_pred, average='weighted')
recall_score(y_true, y_pred, average='weighted')
f1_score(y_true, y_pred, average='weighted')
```

### 8.6 Confusion Matrix
**Mathematical Structure:**
$$\text{CM}[i,j] = \text{Number of samples from class } i \text{ predicted as class } j$$

**Code Implementation:**
```python
# From: src/evaluation.py (lines 34-35)
cm = confusion_matrix(y_true, y_pred)
# Returns 5×5 matrix for 5 waste classes
```

### 8.7 Dataset Distribution Calculation
**Mathematical Formula:**
$$\text{Percentage}_c = \frac{\text{Count}_c}{\text{Total Count}} \times 100\%$$

**Code Implementation:**
```python
# From: utils/dataset_utils.py (lines 83-85)
total_images = sum(counts)
for class_name, count in class_counts.items():
    percentage = (count / total_images) * 100 if total_images > 0 else 0
```

---

## 9. ATTENTION MECHANISM

### 9.1 Channel Attention Block
**Mathematical Formula:**
$$\text{Attention}(X) = X \otimes \mathbf{a}$$

**Where attention weights are calculated as:**
$$\mathbf{a} = \sigma(\text{Dense}(\text{ReLU}(\text{GlobalAvgPool}(X))))$$

**Code Implementation:**
```python
# From: src/model.py (lines 126-145)
def attention_block(self, inputs, filters):
    # Global average pooling: reduces spatial dimensions
    gap = layers.GlobalAveragePooling2D()(inputs)
    
    # First dense layer with ReLU: learn attention patterns
    gap_dense = layers.Dense(filters, activation='relu')(gap)
    
    # Second dense layer with Sigmoid: produce attention weights [0, 1]
    gap_dense = layers.Dense(filters, activation='sigmoid')(gap_dense)
    
    # Reshape to match spatial dimensions (1, 1, filters)
    gap_reshaped = layers.Reshape((1, 1, filters))(gap_dense)
    
    # Element-wise multiplication: apply attention weights
    attention = layers.Multiply()([inputs, gap_reshaped])
    
    return attention
```

**Example Calculation:**
- Input: $(H, W, C)$ feature map
- After GlobalAvgPool: $(1, 1, C)$ or vector of length $C$
- After Dense-ReLU: $(1, 1, C)$ with learned non-linear transformation
- After Dense-Sigmoid: $(1, 1, C)$ with values in $[0, 1]$ (attention gates)
- After Multiply: $(H, W, C)$ with each channel scaled by its attention weight

---

## 10. RESIDUAL CONNECTIONS

### 10.1 Residual Block Structure
**Mathematical Formula:**
$$Y = X + F(X)$$

**Where:**
- $X$ = input
- $F(X)$ = convolution operations output
- $Y$ = final output (residual connection adds input to output)

**Code Implementation:**
```python
# From: src/model.py (lines 152-168)
# Block with residual connection
residual = x
x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Conv2D(64, (3, 3), padding='same', activation=None)(x)
x = layers.BatchNormalization()(x)
x = layers.Add()([x, residual])  # Residual connection: X + F(X)
x = layers.Activation('relu')(x)
```

---

## 11. TRANSFER LEARNING & FEATURE EXTRACTION

### 11.1 Pretrained Base Models
**Code Implementation:**
```python
# From: src/model.py (lines 61-77)
if base_model_name.lower() == 'vgg16':
    base_model = VGG16(weights='imagenet', include_top=False, 
                       input_shape=self.input_shape)
elif base_model_name.lower() == 'resnet50':
    base_model = ResNet50(weights='imagenet', include_top=False, 
                          input_shape=self.input_shape)
elif base_model_name.lower() == 'mobilenetv2':
    base_model = MobileNetV2(weights='imagenet', include_top=False, 
                             input_shape=self.input_shape)

# Freeze base model weights
base_model.trainable = False
```

**Formula for Transfer Learning:**
$$\theta_{new} = \theta_{pretrained} + \Delta\theta$$
- $\theta_{pretrained}$ = weights from ImageNet training
- $\Delta\theta$ = weight updates during fine-tuning

---

## 12. TRAINING CALLBACKS

### 12.1 Early Stopping
**Logic:**
Stop training if validation metric doesn't improve for `patience` epochs

**Code Implementation:**
```python
# From: src/train.py (lines 12-17)
EarlyStopping(
    monitor='val_loss',           # Monitor validation loss
    patience=10,                  # Stop if no improvement for 10 epochs
    restore_best_weights=True,    # Restore weights from best epoch
    verbose=1
)
```

### 12.2 Model Checkpoint
**Code Implementation:**
```python
# From: src/train.py (lines 28-32)
ModelCheckpoint(
    filepath=model_save_path,
    monitor='val_accuracy',       # Monitor validation accuracy
    save_best_only=True,          # Only save if accuracy improves
    verbose=1
)
```

---

## 13. DATA SPLIT STRATEGY

### 13.1 Stratified Train-Validation-Test Split
**Mathematical Formula:**
$$\text{Probability(sample in partition)} \approx \text{Class distribution}$$

**Code Implementation:**
```python
# From: src/data_loader.py (lines 67-81)
# First split: 80% temp, 20% test
x_temp, x_test, y_temp, y_test = train_test_split(
    images, labels, 
    test_size=0.2,                # 20% for test
    random_state=42,              # For reproducibility
    stratify=labels               # Preserve class distribution
)

# Second split: 80% train, 20% validation (from temp)
x_train, x_val, y_train, y_val = train_test_split(
    x_temp, y_temp,
    test_size=0.2,                # 20% validation from remaining 80%
    random_state=42,
    stratify=y_temp               # Preserve class distribution
)
```

**Resulting Split:**
- Training: 64% (80% × 80%)
- Validation: 16% (80% × 20%)
- Test: 20%

---

## 14. BATCH PROCESSING

### 14.1 Batch Size & Iteration
**Mathematical Formula:**
$$\text{Iterations per epoch} = \lceil \frac{N}{B} \rceil$$

**Where:**
- $N$ = dataset size
- $B$ = batch size

**Code Implementation:**
```python
# From: src/data_loader.py (lines 37, 52-58)
train_generator = train_datagen.flow(
    x_train, y_train,
    batch_size=32,                # 32 samples per batch
    shuffle=True                  # Shuffle before each epoch
)

val_generator = val_datagen.flow(
    x_val, y_val,
    batch_size=32,
    shuffle=False                 # No shuffle for validation
)
```

---

## 15. GRADIENT UPDATES

### 15.1 Weight Update During Training
**Mathematical Formula (Gradient Descent with Momentum):**
$$\theta_t = \theta_{t-1} - \alpha \nabla L(\theta_{t-1})$$

**Where:**
- $\theta_t$ = weights at step $t$
- $\alpha$ = learning rate
- $\nabla L$ = gradient of loss function

**Adam Optimizer Uses (from Section 6.1):**
- Momentum: $\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\nabla L$
- Adaptive learning rates per parameter

---

## SUMMARY TABLE: Key Mathematical Operations

| Operation | Formula/Range | Purpose | Code Location |
|-----------|---------------|---------|----------------|
| Pixel Normalization | $x' = x/255$ | Input preprocessing | data_loader.py:30 |
| Conv2D | $Y = W * X + b$ | Feature extraction | model.py:18-50 |
| ReLU | $\max(0, x)$ | Non-linearity | model.py throughout |
| Softmax | $e^{x_i}/\sum e^{x_j}$ | Output probabilities | model.py:57,94,185 |
| Batch Norm | Normalize & scale | Distribution control | model.py throughout |
| Dropout | Random masking $p=50\%$ | Regularization | model.py:52,54,56 |
| CrossEntropy | $-\sum \log(p)$ | Loss computation | model.py:93 |
| Adam | Adaptive moment est. | Weight optimization | model.py:89 |
| Accuracy | $\frac{TP+TN}{Total}$ | Performance metric | evaluation.py:10 |
| Precision | $\frac{TP}{TP+FP}$ | Positive prediction accuracy | evaluation.py:12 |
| Recall | $\frac{TP}{TP+FN}$ | True positive detection rate | evaluation.py:15 |
| F1-Score | Harmonic mean | Balance metric | evaluation.py:18 |
| Data Augmentation | Rotation ±20°, Zoom [0.8,1.2] | Training robustness | data_loader.py:35-50 |
| Attention | $X \otimes \sigma(Dense(X))$ | Feature importance | model.py:126-145 |
| Residual | $Y = X + F(X)$ | Gradient preservation | model.py:152-168 |

---

## Configuration Summary

### Image Input
- **Size:** 224×224 pixels
- **Channels:** 3 (RGB)
- **Normalization:** 0-1 range (divide by 255)

### Number of Classes
- 5 waste categories: glass, metal, paper, plastic, organic

### Model Hyperparameters
- **Batch Size:** 32
- **Learning Rate:** 0.001 (0.0001 for transfer learning)
- **Epochs:** 50 (default)
- **Loss Function:** Sparse Categorical Crossentropy
- **Optimizer:** Adam
- **Regularization:** Dropout (0.2-0.5), Batch Normalization

### Data Split
- **Training:** 64%
- **Validation:** 16%
- **Test:** 20%
