"""
Utilities for loading and preprocessing the FER2013 dataset.
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

def download_fer2013():
    """
    Downloads the FER2013 dataset if not already present.
    Returns path to the dataset file.
    """
    # Define the Kaggle dataset details
    DATASET_URL = "https://www.kaggle.com/datasets/msambare/fer2013"
    local_path = os.path.join(os.path.dirname(__file__), 'fer2013.csv')
    
    if not os.path.exists(local_path):
        print(f"""
        Please download the FER2013 dataset from {DATASET_URL}
        and place fer2013.csv in the same directory as this script.
        
        Steps:
        1. Go to {DATASET_URL}
        2. Click 'Download'
        3. Move the downloaded fer2013.csv to {local_path}
        """)
        return None
    return local_path

def load_fer2013(validation_split=0.2, test_split=0.1):
    """
    Loads and preprocesses the FER2013 dataset.
    Returns (x_train, y_train), (x_val, y_val), (x_test, y_test)
    """
    dataset_path = download_fer2013()
    if dataset_path is None:
        # For testing, return tiny random dataset
        print("Using random test data since FER2013 is not available...")
        x = np.random.rand(1000, 48, 48, 1).astype('float32')
        y = np.random.randint(0, 7, 1000)
        y = to_categorical(y, 7)
        
        split1 = int(len(x) * (1 - validation_split - test_split))
        split2 = int(len(x) * (1 - test_split))
        
        return (x[:split1], y[:split1]), \
               (x[split1:split2], y[split1:split2]), \
               (x[split2:], y[split2:])
    
    # Load the real dataset
    df = pd.read_csv(dataset_path)
    
    # Convert string pixels to numpy arrays
    x = np.array([np.fromstring(pixel, dtype=int, sep=' ') 
                  for pixel in df['pixels'].values])
    x = x.reshape(-1, 48, 48, 1).astype('float32') / 255.0
    y = to_categorical(df['emotion'].values, 7)
    
    # Split the data
    split1 = int(len(x) * (1 - validation_split - test_split))
    split2 = int(len(x) * (1 - test_split))
    
    return (x[:split1], y[:split1]), \
           (x[split1:split2], y[split1:split2]), \
           (x[split2:], y[split2:])

def data_augmentation():
    """
    Creates a data augmentation pipeline for training.
    """
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])

def preprocess_image(image):
    """
    Preprocesses a single image for prediction.
    Expects a PIL Image object.
    Returns a numpy array ready for model prediction.
    """
    # Convert to grayscale if needed
    if image.mode != 'L':
        image = image.convert('L')
    
    # Resize to 48x48
    image = image.resize((48, 48))
    
    # Convert to numpy array and normalize
    x = np.array(image).astype('float32')
    x = x / 255.0
    x = x.reshape(1, 48, 48, 1)
    
    return x

# Emotion labels
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']