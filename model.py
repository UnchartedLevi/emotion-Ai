"""""""""

Emotion Detection Model Training Script with balanced class weights and improved architecture

"""Emotion Detection Model Training ScriptTraining script for the emotion detection model.



import argparse

import numpy as np

import tensorflow as tfThis script trains a CNN model on the FER2013 dataset for facial emotion recognition.This script contains a ready-to-run template to train a Keras model on FER2013 or your own dataset.

from tensorflow.keras.models import Model

from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization, It uses data augmentation and modern architecture with residual connections.It will save a model file named: STUDENT_EMOTION_MODEL.h5 in the project root after training.

                                   MaxPooling2D, Dropout, Dense,

                                   Add, Activation, GlobalAveragePooling2D)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateauUsage:How to use (high level):

from tensorflow.keras.regularizers import l2

from tensorflow.keras.utils import to_categorical

from sklearn.utils.class_weight import compute_class_weight

- Install dependencies from requirements.txt

from data_utils import load_fer2013, data_augmentation, EMOTIONS

The script will:- Run: python model.py --epochs 30 --batch-size 64

MODEL_NAMES = ['STUDENT_EMOTION_MODEL.h5', 'EMOTION_MODEL_PLACEHOLDER.h5']

1. Download FER2013 dataset if not present (you need to manually download from Kaggle)

def create_class_weights(y):

    """Create balanced class weights."""2. Preprocess images and split into train/val/testNote: This file will not automatically download FER2013. You must provide data or modify the loader.

    y_integers = np.argmax(y, axis=1)

    class_weights = compute_class_weight(3. Train the model with data augmentation"""

        class_weight='balanced',

        classes=np.unique(y_integers),4. Save the best model during training

        y=y_integers

    )"""import os

    return dict(enumerate(class_weights))

import argparse

def attention_module(x, channels):

    """Attention module to focus on important facial features."""import argparse

    # Spatial attention

    avg_pool = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x)import numpy as nptry:

    max_pool = tf.keras.layers.GlobalMaxPooling2D(keepdims=True)(x)

    import tensorflow as tf    import numpy as np

    conv = Conv2D(1, 7, padding='same', activation='sigmoid')(

        tf.keras.layers.Concatenate()([avg_pool, max_pool])from tensorflow.keras.models import Model, Sequential    from tensorflow.keras.models import Sequential

    )

    from tensorflow.keras.layers import (Input, Conv2D, BatchNormalization,     from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

    return x * conv

                                   MaxPooling2D, Dropout, Flatten, Dense,    from tensorflow.keras.optimizers import Adam

def residual_block(x, filters, kernel_size=3, stride=1):

    """Enhanced residual block with attention."""                                   Add, Activation, GlobalAveragePooling2D)    from tensorflow.keras.utils import to_categorical

    shortcut = x

    from tensorflow.keras.optimizers import Adam    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

    # First convolution path

    x = Conv2D(filters, kernel_size, strides=stride, padding='same',from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau    TF_OK = True

               kernel_regularizer=l2(1e-4))(x)

    x = BatchNormalization()(x)from tensorflow.keras.regularizers import l2except Exception as e:

    x = Activation('relu')(x)

        print('TensorFlow/Keras not available:', e)

    # Second convolution path

    x = Conv2D(filters, kernel_size, padding='same',from data_utils import load_fer2013, data_augmentation, EMOTIONS    TF_OK = False

               kernel_regularizer=l2(1e-4))(x)

    x = BatchNormalization()(x)

    

    # Adjust shortcut dimensions if neededMODEL_NAMES = ['STUDENT_EMOTION_MODEL.h5', 'EMOTION_MODEL_PLACEHOLDER.h5']MODEL_OUT = 'STUDENT_EMOTION_MODEL.h5'

    if stride != 1 or shortcut.shape[-1] != filters:

        shortcut = Conv2D(filters, 1, strides=stride, padding='same')(shortcut)EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

        shortcut = BatchNormalization()(shortcut)

    def residual_block(x, filters, kernel_size=3, stride=1):

    # Add attention

    x = attention_module(x, filters)    """Create a residual block with batch normalization."""def build_model(input_shape=(48,48,1), num_classes=7):

    

    # Combine paths    shortcut = x    model = Sequential()

    x = Add()([shortcut, x])

    x = Activation('relu')(x)        model.add(Conv2D(32, (3,3), activation='relu', input_shape=input_shape))

    return x

    x = Conv2D(filters, kernel_size, strides=stride, padding='same',    model.add(BatchNormalization())

def build_model(input_shape=(48, 48, 1), num_classes=7):

    """Build an enhanced CNN with attention and deep supervision."""               kernel_regularizer=l2(1e-4))(x)    model.add(MaxPooling2D((2,2)))

    inputs = Input(shape=input_shape)

        x = BatchNormalization()(x)

    # Initial feature extraction

    x = Conv2D(32, 3, padding='same')(inputs)    x = Activation('relu')(x)    model.add(Conv2D(64, (3,3), activation='relu'))

    x = BatchNormalization()(x)

    x = Activation('relu')(x)        model.add(BatchNormalization())

    

    # First block - detailed features    x = Conv2D(filters, kernel_size, padding='same',    model.add(MaxPooling2D((2,2)))

    x = residual_block(x, 32)

    x = residual_block(x, 32)               kernel_regularizer=l2(1e-4))(x)

    x = MaxPooling2D(2)(x)

    x = Dropout(0.3)(x)    x = BatchNormalization()(x)    model.add(Conv2D(128, (3,3), activation='relu'))

    

    # Second block - expression features        model.add(BatchNormalization())

    x = residual_block(x, 64)

    x = residual_block(x, 64)    if stride != 1 or shortcut.shape[-1] != filters:    model.add(MaxPooling2D((2,2)))

    x = MaxPooling2D(2)(x)

    x = Dropout(0.3)(x)        shortcut = Conv2D(filters, 1, strides=stride, padding='same')(shortcut)

    

    # Third block - emotional context        shortcut = BatchNormalization()(shortcut)    model.add(Flatten())

    x = residual_block(x, 128)

    x = residual_block(x, 128)        model.add(Dense(128, activation='relu'))

    x = MaxPooling2D(2)(x)

    x = Dropout(0.3)(x)    x = Add()([shortcut, x])    model.add(Dropout(0.5))

    

    # Fourth block - high-level emotion features    x = Activation('relu')(x)    model.add(Dense(num_classes, activation='softmax'))

    x = residual_block(x, 256)

    x = GlobalAveragePooling2D()(x)    return x

    x = Dropout(0.5)(x)

        model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

    # Classification head

    x = Dense(256, activation='relu')(x)def build_model(input_shape=(48, 48, 1), num_classes=7):    return model

    x = BatchNormalization()(x)

    x = Dropout(0.5)(x)    """Build a deep CNN with residual connections for emotion recognition."""

    x = Dense(128, activation='relu')(x)

    x = BatchNormalization()(x)    inputs = Input(shape=input_shape)def load_data(path):

    x = Dropout(0.5)(x)

            # Placeholder loader: the user should replace this with code to load FER2013 or their dataset.

    outputs = Dense(num_classes, activation='softmax')(x)

        # Initial convolution    # For quick tests, this can create random data (not useful for real predictions).

    model = Model(inputs=inputs, outputs=outputs)

    return model    x = Conv2D(32, 3, padding='same')(inputs)    x_train = np.random.rand(200,48,48,1).astype('float32')



def main():    x = BatchNormalization()(x)    y_train = to_categorical(np.random.randint(0,7,200), num_classes=7)

    parser = argparse.ArgumentParser(description='Train emotion recognition model')

    parser.add_argument('--epochs', type=int, default=100,    x = Activation('relu')(x)    x_val = np.random.rand(50,48,48,1).astype('float32')

                      help='number of epochs to train')

    parser.add_argument('--batch-size', type=int, default=64,        y_val = to_categorical(np.random.randint(0,7,50), num_classes=7)

                      help='training batch size')

    parser.add_argument('--learning-rate', type=float, default=0.001,    # Residual blocks    return (x_train, y_train), (x_val, y_val)

                      help='initial learning rate')

    args = parser.parse_args()    x = residual_block(x, 32)

    

    # Load and preprocess data    x = MaxPooling2D(2)(x)

    print("Loading FER2013 dataset...")

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_fer2013()    x = Dropout(0.25)(x)def main():

    

    # Compute class weights for balanced training        parser = argparse.ArgumentParser(description='Train emotion detection model')

    class_weights = create_class_weights(y_train)

    print("Class weights:", class_weights)    x = residual_block(x, 64, stride=1)    parser.add_argument('--epochs', type=int, default=10)

    

    # Create data augmentation pipeline    x = MaxPooling2D(2)(x)    parser.add_argument('--batch-size', type=int, default=32)

    aug = data_augmentation()

        x = Dropout(0.25)(x)    parser.add_argument('--out', type=str, default=MODEL_OUT)

    # Build and compile model

    print("Building enhanced model with attention...")        args = parser.parse_args()

    model = build_model()

    model.compile(    x = residual_block(x, 128, stride=1)

        optimizer=Adam(learning_rate=args.learning_rate),

        loss='categorical_crossentropy',    x = MaxPooling2D(2)(x)    if not TF_OK:

        metrics=['accuracy', 'AUC']

    )    x = Dropout(0.25)(x)        print('TensorFlow/Keras not available. Install requirements and try again.')

    model.summary()

                return

    # Enhanced callbacks

    callbacks = [    x = residual_block(x, 256, stride=1)

        ModelCheckpoint(

            MODEL_NAMES[0],    x = GlobalAveragePooling2D()(x)    (x_train, y_train), (x_val, y_val) = load_data(None)

            monitor='val_accuracy',

            save_best_only=True,    x = Dropout(0.5)(x)    model = build_model(input_shape=(48,48,1), num_classes=len(EMOTIONS))

            mode='max',

            verbose=1    

        ),

        EarlyStopping(    # Dense layers    callbacks = [

            monitor='val_accuracy',

            patience=15,    x = Dense(128, activation='relu')(x)        ModelCheckpoint(args.out, save_best_only=True, monitor='val_accuracy', mode='max'),

            restore_best_weights=True,

            verbose=1    x = BatchNormalization()(x)        EarlyStopping(monitor='val_accuracy', patience=6, mode='max', restore_best_weights=True)

        ),

        ReduceLROnPlateau(    x = Dropout(0.5)(x)    ]

            monitor='val_loss',

            factor=0.2,    

            patience=8,

            min_lr=1e-6,    outputs = Dense(num_classes, activation='softmax')(x)    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks)

            verbose=1

        )        print('Training finished. Best model saved to', args.out)

    ]

        model = Model(inputs=inputs, outputs=outputs)

    # Train with class weights

    print("Training model with balanced class weights...")    return modelif __name__ == '__main__':

    history = model.fit(

        aug.flow(x_train, y_train, batch_size=args.batch_size),    main()

        validation_data=(x_val, y_val),

        epochs=args.epochs,def main():

        callbacks=callbacks,    parser = argparse.ArgumentParser(description='Train emotion recognition model')

        class_weight=class_weights,    parser.add_argument('--epochs', type=int, default=50,

        steps_per_epoch=len(x_train) // args.batch_size                        help='number of epochs to train')

    )    parser.add_argument('--batch-size', type=int, default=32,

                            help='training batch size')

    # Evaluate    parser.add_argument('--learning-rate', type=float, default=0.001,

    print("\nEvaluating on test set...")                        help='initial learning rate')

    test_loss, test_acc, test_auc = model.evaluate(x_test, y_test, verbose=0)    args = parser.parse_args()

    print(f"Test accuracy: {test_acc:.4f}")    

    print(f"Test AUC: {test_auc:.4f}")    # Load and preprocess data

        print("Loading FER2013 dataset...")

    # Test predictions distribution    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_fer2013()

    print("\nChecking prediction distribution...")    

    test_preds = model.predict(x_test)    # Create data augmentation pipeline

    pred_classes = np.argmax(test_preds, axis=1)    aug = data_augmentation()

    for i, emotion in enumerate(EMOTIONS):    

        count = np.sum(pred_classes == i)    # Build and compile model

        percentage = (count / len(pred_classes)) * 100    print("Building model...")

        print(f"{emotion}: {percentage:.1f}% ({count} predictions)")    model = build_model()

        model.compile(

    # Save final model        optimizer=Adam(learning_rate=args.learning_rate),

    for name in MODEL_NAMES:        loss='categorical_crossentropy',

        model.save(name)        metrics=['accuracy']

        print(f"Saved model to {name}")    )

    model.summary()

if __name__ == '__main__':    

    main()    # Callbacks
    callbacks = [
        ModelCheckpoint(
            MODEL_NAMES[0],
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train
    print("Training model...")
    history = model.fit(
        aug.flow(x_train, y_train, batch_size=args.batch_size),
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        callbacks=callbacks,
        steps_per_epoch=len(x_train) // args.batch_size
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Save final model
    for name in MODEL_NAMES:
        model.save(name)
        print(f"Saved model to {name}")

if __name__ == '__main__':
    main()