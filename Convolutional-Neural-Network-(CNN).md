# Packages prerequisite

* tensorflow 2.3.1
* onnx 1.8.0
* keras2onnx 1.7.1

# Step1: Train the model following Tensorfor 2.x Guide

[https://www.tensorflow.org/tutorials/images/cnn](https://www.tensorflow.org/tutorials/images/cnn)

```python
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

# Create the convolutional base
model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(10))


# compile and train
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=3, 
                    validation_data=(test_images, test_labels))

# save to HDF5 format
model.save('cnn.h5')
```

# Step 2: Convert Keras model to ONNX model

```python
from tensorflow.keras.models import load_model 
import keras2onnx
import onnx

# convert to ONNX
model = load_model('cnn.h5')
model.summary()

onnx_model = keras2onnx.convert_keras(model, model.name)
onnx.save_model(onnx_model, "cnn.onnx")
```

# Step 3: Compile to ONNX-MLIR binary model

```shell
onnx-mlir --EmitJNI cnn.onnx
JNI archive cnn.jar has been compiled.
```