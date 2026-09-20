import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc
import numpy as np
import json

def create_loss_plot(training_losses=None, validation_losses=None, json_path=None):
    if json_path:
        with open(json_path, 'r') as file:
            json_data = json.load(file)
            training_losses = json_data['epoch_train_loss']
            validation_losses = json_data['epoch_val_loss']
    fig = plt.figure(figsize=(10, 5))
    plt.plot(training_losses, label='Training Loss')
    plt.plot(validation_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    return fig

def plot_roc_curve(y_test_list=None, y_pred_list=None, json_path=None):
    if json_path:
        with open(json_path, 'r') as file:
            json_data = json.load(file)
            fpr = json_data['roc_auc_data']['fpr']
            tpr = json_data['roc_auc_data']['tpr']
            roc_auc_val = json_data['roc_auc_data']['roc_auc_val']
    else:
        fpr, tpr, thresholds = roc_curve(y_test_list, y_pred_list)
        roc_auc_val = auc(fpr, tpr)
        tpr = tpr.tolist()
        fpr = fpr.tolist()
    fig = plt.figure(figsize=(10, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc_val)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    roc_auc_data = {'fpr': fpr, 'tpr': tpr, 'roc_auc_val': roc_auc_val}
    return (fig, roc_auc_data)

def plot_actual_vs_predicted(y_test_list=None, y_pred_list=None, axis_range=[0, 1], eval_metrics=None, json_path=None):
    if json_path:
        with open(json_path, 'r') as file:
            json_data = json.load(file)
            y_test_list = json_data['pred_data']['actual']
            y_pred_list = json_data['pred_data']['preds']
            eval_metrics = json_data['main']
    fig, ax = plt.subplots(figsize=(8, 8))
    y_test_list = np.asarray(y_test_list, dtype=np.float32).flatten()
    y_pred_list = np.asarray(y_pred_list, dtype=np.float32).flatten()
    ax.scatter(y_test_list, y_pred_list, color='darkorange', alpha=0.1, label='Predicted vs Actual')
    min_val = min(min(y_test_list), min(y_pred_list), axis_range[0])
    max_val = max(max(y_test_list), max(y_pred_list), axis_range[1])
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal')
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.set_title('Actual vs. Predicted')
    ax.legend(loc='upper left')
    metrics_text = f"RÂ²: {eval_metrics['r_sq']:.3f}\nRMSE: {eval_metrics['rmse']:.3f}\nSpearman's: {eval_metrics['spearman']:.3f}"
    ax.text(0.95, 0.05, metrics_text, horizontalalignment='right', verticalalignment='bottom', transform=ax.transAxes, fontsize=10, bbox=dict(boxstyle='round', alpha=0.5, facecolor='white'))
    plt.tight_layout()
    return fig

def plot_confusion_matrix_heatmap(cm=None, json_path=None, class_names=None):
    if json_path:
        with open(json_path, 'r') as file:
            json_data = json.load(file)
            cm = json_data['main']['confusion_matrix']
            cm = np.array(cm)
    if cm.ndim == 3:
        num_labels = cm.shape[0]
        fig, axes = plt.subplots(1, num_labels, figsize=(8 * num_labels, 8))
        if num_labels == 1:
            axes = [axes]
        for i in range(num_labels):
            cm_label = cm[i]
            cm_percentage = cm_label.astype('float') / cm_label.sum(axis=1)[:, np.newaxis]
            if class_names is None:
                label_class_names = [f'Class {j}' for j in range(cm_label.shape[0])]
            else:
                label_class_names = class_names
            sns.heatmap(cm_percentage, annot=True, fmt='.2%', cmap='Blues', cbar=False, xticklabels=label_class_names, yticklabels=label_class_names, ax=axes[i])
            axes[i].set_ylabel('Actual')
            axes[i].set_xlabel('Predicted')
            axes[i].set_title(f'Confusion Matrix for Label {i}')
        plt.tight_layout()
        return fig
    elif cm.ndim == 2:
        cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        if class_names is None:
            class_names = [f'Class {i}' for i in range(cm.shape[0])]
        fig, ax = plt.subplots(figsize=(8, 8))
        sns.heatmap(cm_percentage, annot=True, fmt='.2%', cmap='Blues', cbar=False, xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        ax.set_title('Confusion Matrix Heatmap')
        plt.tight_layout()
        return fig
    else:
        raise ValueError('Confusion matrix must be either 2D or 3D.')
import matplotlib.pyplot as plt
import numpy as np
