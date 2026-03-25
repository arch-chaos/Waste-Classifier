"""
Utility functions for dataset preparation and management
"""

import os
import shutil
import zipfile
import requests
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf


def check_dataset_structure(data_path):
    """
    Check if the dataset follows the expected structure
    
    Args:
        data_path: Path to the dataset directory
        
    Returns:
        Boolean indicating if structure is correct
    """
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    if not os.path.exists(data_path):
        print(f"Dataset path does not exist: {data_path}")
        return False
    
    subdirs = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
    
    # Check if all expected classes are present
    missing_classes = set(expected_classes) - set(subdirs)
    if missing_classes:
        print(f"Missing classes in dataset: {missing_classes}")
        print(f"Found classes: {subdirs}")
        return False
    
    # Count images in each class
    class_counts = {}
    for class_name in expected_classes:
        class_path = os.path.join(data_path, class_name)
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        class_counts[class_name] = len(images)
    
    print("Dataset structure is correct:")
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count} images")
    
    return True


def resize_images_in_directory(source_dir, target_dir, target_size=(224, 224)):
    """
    Resize all images in a directory structure to a target size
    
    Args:
        source_dir: Source directory with class subdirectories
        target_dir: Target directory to save resized images
        target_size: Target size for images (width, height)
    """
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    for class_name in expected_classes:
        source_class_path = os.path.join(source_dir, class_name)
        target_class_path = os.path.join(target_dir, class_name)
        
        if not os.path.exists(source_class_path):
            continue
        
        if not os.path.exists(target_class_path):
            os.makedirs(target_class_path)
        
        # Process all images in the class directory
        for img_name in os.listdir(source_class_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                source_img_path = os.path.join(source_class_path, img_name)
                target_img_path = os.path.join(target_class_path, img_name)
                
                try:
                    # Load and resize image
                    img = cv2.imread(source_img_path)
                    img_resized = cv2.resize(img, target_size)
                    
                    # Save resized image
                    cv2.imwrite(target_img_path, img_resized)
                except Exception as e:
                    print(f"Error processing {source_img_path}: {e}")


def analyze_dataset_distribution(data_path):
    """
    Analyze the distribution of images in the dataset
    
    Args:
        data_path: Path to the dataset directory
    """
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    class_counts = {}
    for class_name in expected_classes:
        class_path = os.path.join(data_path, class_name)
        if os.path.exists(class_path):
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            class_counts[class_name] = len(images)
        else:
            class_counts[class_name] = 0
    
    # Create visualization
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(classes, counts, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'orange'])
    plt.title('Distribution of Waste Categories in Dataset')
    plt.xlabel('Waste Category')
    plt.ylabel('Number of Images')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                str(count), ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results/dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    total_images = sum(counts)
    print(f"Total images in dataset: {total_images}")
    print("Images per class:")
    for class_name, count in class_counts.items():
        percentage = (count / total_images) * 100 if total_images > 0 else 0
        print(f"  {class_name}: {count} ({percentage:.1f}%)")
    
    return class_counts


def validate_image_files(data_path):
    """
    Validate that all image files in the dataset are readable
    
    Args:
        data_path: Path to the dataset directory
    """
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    invalid_files = []
    
    for class_name in expected_classes:
        class_path = os.path.join(data_path, class_name)
        if not os.path.exists(class_path):
            continue
        
        for img_name in os.listdir(class_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_path, img_name)
                
                try:
                    # Try to open the image
                    img = cv2.imread(img_path)
                    if img is None:
                        invalid_files.append(img_path)
                except Exception as e:
                    invalid_files.append(img_path)
                    print(f"Error reading {img_path}: {e}")
    
    if invalid_files:
        print(f"Found {len(invalid_files)} invalid image files:")
        for file_path in invalid_files[:10]:  # Show first 10
            print(f"  - {file_path}")
        if len(invalid_files) > 10:
            print(f"  ... and {len(invalid_files)-10} more")
    else:
        print("All image files are valid.")
    
    return invalid_files


def create_subset_dataset(source_dir, target_dir, subset_ratio=0.1):
    """
    Create a subset of the dataset for testing purposes
    
    Args:
        source_dir: Source directory with full dataset
        target_dir: Target directory to save subset
        subset_ratio: Ratio of images to include in subset (0.0 to 1.0)
    """
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
    
    for class_name in expected_classes:
        source_class_path = os.path.join(source_dir, class_name)
        target_class_path = os.path.join(target_dir, class_name)
        
        if not os.path.exists(source_class_path):
            continue
        
        if not os.path.exists(target_class_path):
            os.makedirs(target_class_path)
        
        # Get all images in class
        all_images = [f for f in os.listdir(source_class_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Select subset
        num_to_select = max(1, int(len(all_images) * subset_ratio))  # At least 1 image
        selected_images = np.random.choice(all_images, num_to_select, replace=False)
        
        # Copy selected images to target directory
        for img_name in selected_images:
            source_img_path = os.path.join(source_class_path, img_name)
            target_img_path = os.path.join(target_class_path, img_name)
            shutil.copy2(source_img_path, target_img_path)
        
        print(f"Copied {len(selected_images)} images from {class_name} to subset")


def download_sample_dataset_if_needed(data_path):
    """
    Placeholder function to download a sample dataset if needed
    In practice, you would implement actual download logic here
    """
    print("Checking for dataset...")
    
    if not os.path.exists(data_path):
        print(f"Dataset directory does not exist: {data_path}")
        print("You need to prepare your dataset with the following structure:")
        print(f"{data_path}/")
        print("  ├── glass/")
        print("  ├── metal/")
        print("  ├── paper/")
        print("  ├── plastic/")
        print("  └── organic/")
        print("")
        print("Each class directory should contain images of that waste type.")
        return False
    else:
        print(f"Dataset found at: {data_path}")
        return True


def calculate_dataset_statistics(data_path):
    """
    Calculate comprehensive statistics about the dataset
    
    Args:
        data_path: Path to the dataset directory
    """
    expected_classes = ['glass', 'metal', 'paper', 'plastic', 'organic']
    
    stats = {
        'total_images': 0,
        'class_counts': {},
        'image_sizes': [],
        'avg_size': None
    }
    
    for class_name in expected_classes:
        class_path = os.path.join(data_path, class_name)
        if not os.path.exists(class_path):
            continue
        
        images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        stats['class_counts'][class_name] = len(images)
        stats['total_images'] += len(images)
        
        # Sample first few images to get size statistics
        sample_images = images[:min(10, len(images))]  # Sample up to 10 images per class
        for img_name in sample_images:
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                stats['image_sizes'].append(img.size)  # (width, height)
            except Exception as e:
                print(f"Error opening {img_path}: {e}")
    
    # Calculate average image size
    if stats['image_sizes']:
        widths = [size[0] for size in stats['image_sizes']]
        heights = [size[1] for size in stats['image_sizes']]
        avg_width = sum(widths) / len(widths)
        avg_height = sum(heights) / len(heights)
        stats['avg_size'] = (avg_width, avg_height)
    
    print(f"Dataset Statistics:")
    print(f"  Total images: {stats['total_images']}")
    print(f"  Average image size: {stats['avg_size']}")
    print(f"  Class distribution:")
    for class_name, count in stats['class_counts'].items():
        print(f"    {class_name}: {count}")
    
    return stats


if __name__ == "__main__":
    print("Dataset utilities module ready.")
    print("Functions available:")
    print("  - check_dataset_structure()")
    print("  - resize_images_in_directory()")
    print("  - analyze_dataset_distribution()")
    print("  - validate_image_files()")
    print("  - create_subset_dataset()")
    print("  - download_sample_dataset_if_needed()")
    print("  - calculate_dataset_statistics()")