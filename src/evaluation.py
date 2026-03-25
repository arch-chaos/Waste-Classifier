import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
import os
import pickle


def calculate_metrics(y_true, y_pred, class_names):
    
    # Calculate basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Calculate per-class metrics
    precision_per_class = precision_score(y_true, y_pred, average=None)
    recall_per_class = recall_score(y_true, y_pred, average=None)
    f1_per_class = f1_score(y_true, y_pred, average=None)
    
    metrics = {
        'overall_accuracy': accuracy,
        'overall_precision': precision,
        'overall_recall': recall,
        'overall_f1_score': f1,
        'per_class_precision': dict(zip(class_names, precision_per_class)),
        'per_class_recall': dict(zip(class_names, recall_per_class)),
        'per_class_f1_score': dict(zip(class_names, f1_per_class))
    }
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_classification_report(y_true, y_pred, class_names, save_path=None):
    
    # Generate classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # Convert to DataFrame for plotting
    import pandas as pd
    df = pd.DataFrame(report).iloc[:-1, :].T  # Exclude 'accuracy' row
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        df.iloc[:-1, :-1],  # Exclude 'support' column and 'accuracy' row
        annot=True, 
        cmap='Blues',
        fmt='.3f'
    )
    plt.title('Classification Report')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def evaluate_model(model, x_test, y_test, class_names, save_results=True, results_dir='results'):
    
    # Make predictions
    y_pred_proba = model.predict(x_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, class_names)
    
    # Print overall metrics
    print("Overall Metrics:")
    print(f"Accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"Precision: {metrics['overall_precision']:.4f}")
    print(f"Recall: {metrics['overall_recall']:.4f}")
    print(f"F1-Score: {metrics['overall_f1_score']:.4f}")
    
    print("\nPer-Class Metrics:")
    for class_name in class_names:
        print(f"{class_name}:")
        print(f"  Precision: {metrics['per_class_precision'][class_name]:.4f}")
        print(f"  Recall: {metrics['per_class_recall'][class_name]:.4f}")
        print(f"  F1-Score: {metrics['per_class_f1_score'][class_name]:.4f}")
    
    # Generate detailed classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    # Create results directory if needed
    if save_results:
        os.makedirs(results_dir, exist_ok=True)
        
        # Save metrics to file
        metrics_path = os.path.join(results_dir, 'evaluation_metrics.pkl')
        with open(metrics_path, 'wb') as f:
            pickle.dump(metrics, f)
        
        # Save detailed report
        report_path = os.path.join(results_dir, 'detailed_report.txt')
        with open(report_path, 'w') as f:
            f.write("Waste Classification Model Evaluation Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Overall Accuracy: {metrics['overall_accuracy']:.4f}\n")
            f.write(f"Overall Precision: {metrics['overall_precision']:.4f}\n")
            f.write(f"Overall Recall: {metrics['overall_recall']:.4f}\n")
            f.write(f"Overall F1-Score: {metrics['overall_f1_score']:.4f}\n\n")
            f.write("Detailed Classification Report:\n")
            f.write(classification_report(y_test, y_pred, target_names=class_names))
    
    # Plot confusion matrix
    cm_path = os.path.join(results_dir, 'confusion_matrix.png') if save_results else None
    plot_confusion_matrix(y_test, y_pred, class_names, save_path=cm_path)
    
    # Plot classification report
    cr_path = os.path.join(results_dir, 'classification_report_heatmap.png') if save_results else None
    plot_classification_report(y_test, y_pred, class_names, save_path=cr_path)
    
    return metrics


def evaluate_predictions_vs_actual(y_true, y_pred, y_pred_proba, class_names, num_samples=9):
    
    # Randomly select samples to visualize
    indices = np.random.choice(len(y_true), size=num_samples, replace=False)
    
    plt.figure(figsize=(15, 15))
    for i, idx in enumerate(indices):
        plt.subplot(3, 3, i + 1)
        
        plt.axis('off')
        
        true_label = class_names[y_true[idx]]
        pred_label = class_names[y_pred[idx]]
        confidence = y_pred_proba[idx][y_pred[idx]]
        
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}', 
                  color=color, fontsize=10)
    
    plt.tight_layout()
    plt.show()


def compare_models(model_results, model_names, metric='accuracy'):
    
    import pandas as pd
    
    # Extract the specified metric for each model
    metric_values = []
    for result in model_results:
        if metric == 'accuracy':
            metric_values.append(result['overall_accuracy'])
        elif metric == 'precision':
            metric_values.append(result['overall_precision'])
        elif metric == 'recall':
            metric_values.append(result['overall_recall'])
        elif metric == 'f1':
            metric_values.append(result['overall_f1_score'])
        else:
            raise ValueError(f"Unknown metric: {metric}")
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
        'Model': model_names,
        f'{metric.capitalize()}': metric_values
    })
    
    # Sort by metric value
    comparison_df = comparison_df.sort_values(by=f'{metric.capitalize()}', ascending=False)
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    bars = plt.bar(comparison_df['Model'], comparison_df[f'{metric.capitalize()}'])
    plt.title(f'Model Comparison - {metric.capitalize()}')
    plt.ylabel(metric.capitalize())
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'results/model_comparison_{metric}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return comparison_df


def save_evaluation_results(metrics, filepath="results/final_evaluation.json"):
    import json
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            serializable_metrics[key] = {k: float(v) if isinstance(v, (np.float32, np.float64)) else v for k, v in value.items()}
        elif isinstance(value, (np.float32, np.float64)):
            serializable_metrics[key] = float(value)
        else:
            serializable_metrics[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)


def main():
    print("Evaluation module ready.")
    print("To use: import this module and call evaluate_model() with your trained model and test data")


if __name__ == "__main__":
    main()