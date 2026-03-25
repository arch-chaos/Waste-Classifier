import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.optimizers import Adam
import numpy as np


class WasteClassificationModel:
    
    def __init__(self, input_shape=(224, 224, 3), num_classes=5, model_type='custom'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        
    def build_custom_cnn(self):
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Fifth Convolutional Block
            layers.Conv2D(512, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Flatten and Dense layers
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_transfer_learning_model(self, base_model_name='vgg16'):
        # Select base model
        if base_model_name.lower() == 'vgg16':
            base_model = VGG16(weights='imagenet', include_top=False, input_shape=self.input_shape)
        elif base_model_name.lower() == 'resnet50':
            base_model = ResNet50(weights='imagenet', include_top=False, input_shape=self.input_shape)
        elif base_model_name.lower() == 'mobilenetv2':
            base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=self.input_shape)
        else:
            raise ValueError(f"Unsupported base model: {base_model_name}")
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classifier on top
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_model(self):
        if self.model_type == 'custom':
            self.model = self.build_custom_cnn()
        elif self.model_type in ['vgg16', 'resnet50', 'mobilenetv2']:
            self.model = self.build_transfer_learning_model(self.model_type)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        return self.model
    
    def compile_model(self, learning_rate=0.001):
        if self.model is None:
            self.build_model()
        
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def get_model_summary(self):
        if self.model is None:
            self.build_model()
        return self.model.summary()


class AdvancedWasteModel:
    
    def __init__(self, input_shape=(224, 224, 3), num_classes=5):
        self.input_shape = input_shape
        self.num_classes = num_classes
        
    def attention_block(self, inputs, filters):
        # Global average pooling
        gap = layers.GlobalAveragePooling2D()(inputs)
        gap_dense = layers.Dense(filters, activation='relu')(gap)
        gap_dense = layers.Dense(filters, activation='sigmoid')(gap_dense)
        
        # Reshape to match spatial dimensions
        gap_reshaped = layers.Reshape((1, 1, filters))(gap_dense)
        
        # Apply attention
        attention = layers.Multiply()([inputs, gap_reshaped])
        
        return attention
    
    def build_advanced_model(self):
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial conv layer
        x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
        
        # Residual blocks with attention
        # Block 1
        residual = x
        x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, (3, 3), padding='same', activation=None)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)
        
        # Attention block
        x = self.attention_block(x, 64)
        
        # Block 2
        residual = x
        x = layers.Conv2D(128, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(128, (3, 3), padding='same', activation=None)(x)
        x = layers.BatchNormalization()(x)
        # Adjust channels if needed
        if residual.shape[-1] != 128:
            residual = layers.Conv2D(128, (1, 1), padding='same')(residual)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)
        
        # Attention block
        x = self.attention_block(x, 128)
        
        # Block 3
        residual = x
        x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, (3, 3), padding='same', activation=None)(x)
        x = layers.BatchNormalization()(x)
        # Adjust channels if needed
        if residual.shape[-1] != 256:
            residual = layers.Conv2D(256, (1, 1), padding='same')(residual)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)
        
        # Attention block
        x = self.attention_block(x, 256)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs)
        return model


def create_model(model_type='custom', input_shape=(224, 224, 3), num_classes=5, learning_rate=0.001):
    if model_type == 'advanced':
        model_builder = AdvancedWasteModel(input_shape, num_classes)
        model = model_builder.build_advanced_model()
    else:
        model_builder = WasteClassificationModel(input_shape, num_classes, model_type)
        model = model_builder.compile_model(learning_rate=learning_rate)
    
    return model


if __name__ == "__main__":
    print("Testing model creation...")
    
    custom_model = create_model('custom', num_classes=5)
    print("\nCustom CNN Model Summary:")
    print(custom_model.summary())
    
    vgg_model = create_model('vgg16', num_classes=5)
    print("\nVGG16 Transfer Learning Model Summary:")
    print(vgg_model.summary())
    
    print("\nModels created successfully!")