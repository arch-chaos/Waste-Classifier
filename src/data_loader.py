import os
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns

class WasteDataLoader:
    def __init__(self, data_path, img_size=(224, 224), batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = ['glass', 'metal', 'paper', 'plastic', 'organic']
        
    def load_data_from_directory(self):
        images = []
        labels = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.data_path, class_name)
            if os.path.exists(class_path):
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_path, img_name)
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.resize(img, self.img_size)
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            images.append(img)
                            labels.append(class_idx)
        
        return np.array(images), np.array(labels)
    
    def preprocess_images(self, images):
        images = images.astype('float32') / 255.0
        return images
    
    def get_data_generators(self, x_train, y_train, x_val, y_val):
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            fill_mode='nearest'
        )
        
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        train_generator = train_datagen.flow(
            x_train, y_train,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        val_generator = val_datagen.flow(
            x_val, y_val,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        return train_generator, val_generator
    
    def visualize_sample_images(self, images, labels, num_samples=9):
        plt.figure(figsize=(10, 10))
        for i in range(min(num_samples, len(images))):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i])
            plt.title(f'{self.class_names[labels[i]]}')
            plt.axis('off')
        plt.tight_layout()
        plt.show()


def load_and_prepare_data(data_path, test_size=0.2, val_size=0.2, img_size=(224, 224), batch_size=32):
    loader = WasteDataLoader(data_path, img_size, batch_size)
    
    print("Loading images...")
    images, labels = loader.load_data_from_directory()
    
    print(f"Total images loaded: {len(images)}")
    print(f"Class distribution: {np.bincount(labels)}")
    
    x_temp, x_test, y_temp, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
    )
    
    x_train = loader.preprocess_images(x_train)
    x_val = loader.preprocess_images(x_val)
    x_test = loader.preprocess_images(x_test)
    
    print(f"Training set size: {x_train.shape}")
    print(f"Validation set size: {x_val.shape}")
    print(f"Test set size: {x_test.shape}")
    
    train_gen, val_gen = loader.get_data_generators(x_train, y_train, x_val, y_val)
    
    return {
        'train_generator': train_gen,
        'val_generator': val_gen,
        'x_test': x_test,
        'y_test': y_test,
        'class_names': loader.class_names,
        'num_classes': len(loader.class_names)
    }


if __name__ == "__main__":
    print("Data loader module ready.")
    print("To use: import this module and call load_and_prepare_data() with your data path")