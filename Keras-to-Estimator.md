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

[https://www.tensorflow.org/tutorials/estimator/keras_model_to_estimator](https://www.tensorflow.org/tutorials/estimator/keras_model_to_estimator)

```python
import tensorflow as tf
import numpy as np
import pandas as pd
import tensorflow_datasets as tfds

model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(16, activation='relu', input_shape=(4,)),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(3)
])

model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              optimizer='adam')

def input_fn():
    split = tfds.Split.TRAIN
    dataset = tfds.load('iris', split=split, as_supervised=True)
    dataset = dataset.map(lambda features, labels: ({'dense_input':features}, labels))
    dataset = dataset.batch(32).repeat()
    return dataset

# train the model
import tempfile
model_dir = tempfile.mkdtemp()
keras_estimator = tf.keras.estimator.model_to_estimator(
    keras_model=model, model_dir=model_dir)

keras_estimator.train(input_fn=input_fn, steps=500)

# export SavedModel
def serving_input_fn():
    """Build the serving inputs."""
    input_name = model.input_names[0]
    input_shape = model.input_shape
    inputs = {input_name: tf.keras.Input(name=input_name, shape=input_shape, dtype=tf.float32)}

    return tf.estimator.export.ServingInputReceiver(inputs, inputs)

keras_estimator.export_saved_model("keras2estimator", serving_input_fn)
```

Step 2: Convert Tensorflow model to ONNX model

```shell
$ python -m tf2onnx.convert --saved-model ./keras2estimator/1609306709 --output keras2esitmator.onnx --opset 10
```

![Keras2Estimator ONNX](https://github.com/shizy818/onnx-mlir/blob/wiki/keras2estimator.png)