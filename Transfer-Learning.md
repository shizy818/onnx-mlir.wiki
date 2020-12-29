# Prerequisite

* tensorflow 2.3.1
* onnx 1.7.0
* tf2onnx 1.7.2
* pytest-benchmark 3.2.3
* protobuf 3.12.0
* onnxruntime 1.5.3
* onnx-mlir
* google benchmark

# Step1: Train the model following Tensorfor 2.x Guide

[https://www.tensorflow.org/tutorials/images/transfer_learning](https://www.tensorflow.org/tutorials/images/transfer_learning)

```python
import numpy as np
import os
import tensorflow as tf

from tensorflow.keras.preprocessing import image_dataset_from_directory

# download data
path_to_zip = tf.keras.utils.get_file('cats_and_dogs.zip',
                origin='https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip', extract=True)

PATH = os.path.join(os.path.dirname(path_to_zip), 'cats_and_dogs_filtered')
train_dir = os.path.join(PATH, 'train')
validation_dir = os.path.join(PATH, 'validation')

BATCH_SIZE = 32
IMG_SIZE = (160, 160)
train_dataset = image_dataset_from_directory(train_dir,
                                             shuffle=True,
                                             batch_size=BATCH_SIZE,
                                             image_size=IMG_SIZE)
validation_dataset = image_dataset_from_directory(validation_dir,
                                                  shuffle=True,
                                                  batch_size=BATCH_SIZE,
                                                  image_size=IMG_SIZE)

# Create the base model from the pre-trained model MobileNet V2
IMG_SHAPE = IMG_SIZE + (3,)
base_model = tf.keras.applications.MobileNetV2(input_shape=IMG_SHAPE,
                                               include_top=False,
                                               weights='imagenet')

base_model.trainable = False

# model
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

inputs = tf.keras.Input(shape=(160, 160, 3))
x = preprocess_input(inputs)
x = base_model(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(1)(x)
model = tf.keras.Model(inputs, outputs)

# train
base_learning_rate = 0.0001
model.compile(optimizer=tf.keras.optimizers.Adam(lr=base_learning_rate),
              loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=['accuracy'])

initial_epochs = 3
history = model.fit(train_dataset,
                    epochs=initial_epochs,
                    validation_data=validation_dataset)

# save to SavedModel format
model.save('transfer_learning')
```

Step 2: Convert Tensorflow model to ONNX model

```shell
$ python -m tf2onnx.convert --saved-model ./transfer_learn --output transfer_learn.onnx --opset 10
```

![https://github.com/shizy818/onnx-mlir/blob/wiki/transfer_learning.png](https://github.com/shizy818/onnx-mlir/blob/wiki/transfer_learning.png)

# Step 3: Compile to ONNX-MLIR binary model

```shell
$ onnx-mlir --EmitJNI transfer_learning.onnx
error: onnx.Clip: inferShapes() not implemented
.....
error: Shape inference failed, 110 operations couldn't be inferred
```

# Step 4 - 7 Benchmark

| Platform  | Batch size    | onnx-mlir C | onnx-mlir JNI | onnxrt Python | onnxrt C |
| --------- | ------------- | ----------- | ------------- | ------------- | -------- |
| x86       | 1             | x           | x             | 8ms           | 80us     |
| zLinux    | 1