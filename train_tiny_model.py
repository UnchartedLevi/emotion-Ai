
import argparse
import numpy as np

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    TF_OK = True
except Exception as e:
    TF_OK = False

MODEL_NAMES = ['STUDENT_EMOTION_MODEL.h5', 'EMOTION_MODEL_PLACEHOLDER.h5']
EMOTIONS = ['angry','disgust','fear','happy','sad','surprise','neutral']


def build_model(input_shape=(48,48,1), num_classes=7):
    model = Sequential()
    model.add(Conv2D(16,(3,3),activation='relu',input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2,2)))

    model.add(Conv2D(32,(3,3),activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D((2,2)))

    model.add(Flatten())
    model.add(Dense(64,activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(num_classes,activation='softmax'))
    model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    if not TF_OK:
        print('TensorFlow not available in this environment. Install TensorFlow and re-run this script locally.')
        return

    # Create tiny random dataset
    x_train = np.random.rand(200,48,48,1).astype('float32')
    y_train = np.eye(len(EMOTIONS))[np.random.randint(0,len(EMOTIONS),200)]
    x_val = np.random.rand(50,48,48,1).astype('float32')
    y_val = np.eye(len(EMOTIONS))[np.random.randint(0,len(EMOTIONS),50)]

    model = build_model()
    model.fit(x_train, y_train, validation_data=(x_val,y_val), epochs=args.epochs, batch_size=args.batch_size)

    for name in MODEL_NAMES:
        model.save(name)
        print('Saved model to', name)

if __name__ == '__main__':
    main()
