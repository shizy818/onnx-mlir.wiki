# Prerequisite

* tensorflow 2.3.1
* onnx 1.7.0
* keras2onnx 1.7.1
* pytest-benchmark 3.2.3
* protobuf 3.12.0
* onnxruntime 1.5.3
* onnx-mlir
* google benchmark

# Step1: Train the model following Tensorfor 2.x Guide

[https://www.tensorflow.org/tutorials/text/text_generation](https://www.tensorflow.org/tutorials/text/text_generation)

```python
import tensorflow as tf
import numpy as np

# download data
path_to_file = tf.keras.utils.get_file(
    'shakespeare.txt', 'https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt')
text = open(path_to_file, 'rb').read().decode(encoding='utf-8')

# The unique characters in the file
vocab = sorted(set(text))
# Creating a mapping from unique characters to indices
char2idx = {u:i for i, u in enumerate(vocab)}

# Create training examples / targets
text_as_int = np.array([char2idx[c] for c in text])
char_dataset = tf.data.Dataset.from_tensor_slices(text_as_int)

# sequence
seq_length = 100
sequences = char_dataset.batch(seq_length+1, drop_remainder=True)

def split_input_target(chunk):
    input_text = chunk[:-1]
    target_text = chunk[1:]
    return input_text, target_text

# training dataset
dataset = sequences.map(split_input_target)

# batch dataset
BATCH_SIZE = 64
BUFFER_SIZE = 10000
dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE, drop_remainder=True)

# model
vocab_size = len(vocab)
EMBEDDING_DIM = 256
RNN_UNITS = 1024
model = tf.keras.Sequential([
        tf.keras.layers.Embedding(vocab_size, EMBEDDING_DIM,
                              batch_input_shape=[BATCH_SIZE, None]),
        tf.keras.layers.GRU(RNN_UNITS,
                        return_sequences=True,
                        stateful=True,
                        recurrent_initializer='glorot_uniform'),
        tf.keras.layers.Dense(vocab_size)
    ])

def loss(labels, logits):
    return tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)

model.compile(optimizer='adam', loss=loss)

# train
EPOCHS = 3
history = model.fit(dataset, epochs=EPOCHS)


# save to HDF5 format
lstm_model.save('rnn_text_generator.h5')
```

# Step 2: Convert Keras model to ONNX model

```python
from tensorflow.keras.models import load_model 
import keras2onnx
import onnx

# convert to ONNX
model = load_model('rnn_text_generator.h5')
model.summary()

onnx_model = keras2onnx.convert_keras(model, model.name)
onnx.save_model(onnx_model, "rnn_text_generator.onnx")
```

![RNN Text Generator ONNX](https://github.com/shizy818/onnx-mlir/blob/wiki/rnn_text_generator.png)

# Step 3: Compile to ONNX-MLIR binary model

```
$ onnx-mlir --EmitJNI rnn_text_generator.onnx
JNI archive rnn_text_generator.jar has been compiled.
```