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

[https://www.tensorflow.org/tutorials/text/word_embeddings](https://www.tensorflow.org/tutorials/text/word_embeddings)

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow_datasets as tfds

(train_data, test_data), info = tfds.load(
    'imdb_reviews/subwords8k', 
    split = (tfds.Split.TRAIN, tfds.Split.TEST), 
    with_info=True, as_supervised=True)

train_batches = train_data.shuffle(1000).padded_batch(10)
test_batches = test_data.shuffle(1000).padded_batch(10)

# encoder
encoder = info.features['text'].encoder

# model
embedding_dim=16
model = keras.Sequential([
  layers.Embedding(encoder.vocab_size, embedding_dim),
  layers.GlobalAveragePooling1D(),
  layers.Dense(16, activation='relu'),
  layers.Dense(1)
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=['accuracy'])

history = model.fit(
    train_batches,
    epochs=10,
    validation_data=test_batches, validation_steps=20)

# save model
model.save('word_embeddings.h5')
```

# Step 2: Convert Tensorflow model to ONNX model

```shell
$ python -m tf2onnx.convert --saved-model ./word_embeddings --output word_embeddings.onnx --opset 10
```

![Word Embedding ONNX](https://github.com/shizy818/onnx-mlir/blob/wiki/word_embeddings.png)

# Step 3: Compile to ONNX-MLIR binary model

```shell
$ onnx-mlir --EmitJNI word_embeddings.onnx
JNI archive word_embeddings.jar has been compiled.
```


# Step 4 - 7 Benchmark

| Platform  | Batch size    | onnx-mlir C | onnx-mlir JNI | onnxrt Python | onnxrt C |
| --------- | ------------- | ----------- | ------------- | ------------- | -------- |
| x86       | 1             | 435us       | 740us         | 18us          | 13us     |
| zLinux    | 1