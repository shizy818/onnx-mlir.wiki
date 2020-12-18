# Prerequisite

* tensorflow 2.3.1
* onnx 1.8.0
* keras2onnx 1.7.1
* onnx-mlir
* google benchmark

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
$ onnx-mlir --EmitJNI cnn.onnx
JNI archive cnn.jar has been compiled.
```
![CNN ONNX](https://github.com/shizy818/onnx-mlir/blob/wiki/rnn_onnx.png)

# Step 4: Google benchmark test for C

1. Extract `libmodel.so` from `cnn.jar`
```
$ unzip -j cnn.jar libmodel.so
```

2. Copy OMTensor.h & OMtensorList.h to `/usr/local/include/onnx-mlir/Runtime/`. I don't know why those header files are not copied during onnx-mlir `make install`, but test case should requires them.

```
$ cp /root/github/onnx-mlir/include/onnx-mlir/Runtime/OMT* /usr/local/include/onnx-mlir/Runtime/
```

3. run test

main.cc
```cc
#include <OnnxMlirRuntime.h>
#include <stdio.h>
#include <benchmark/benchmark.h>

extern "C" OMTensorList *run_main_graph(OMTensorList *);

static void BM_Cnn_Benchmark(benchmark::State& state) {
  // Perform setup here
  int64_t shape[] = {1, 32, 32, 3};     // NHWC
  int64_t rank = 4;

  // Construct x1 omt filled with 1.
  int sz = 1 * 32 * 32 * 3;
  float x1Data[sz];
  for(int i = 0; i < sz; i++)
    x1Data[i] = 0.5f;
  OMTensor *x1 = omTensorCreate(x1Data, shape, rank, ONNX_TYPE_FLOAT);
  
  // Construct a list of omts as input.
  OMTensor *list[1] = {x1};
  OMTensorList *input = omTensorListCreate(list, 1);

  for (auto _ : state) {
    // This code gets timed
    // Call the compiled onnx model function.
    OMTensorList *outputList = run_main_graph(input);

    // Get the first omt as output.
    OMTensor *y = omTensorListGetOmtByIndex(outputList, 0);
  }
}

// Register the function as a benchmark
BENCHMARK(BM_Cnn_Benchmark)->Iterations(1000);
// Run the benchmark
BENCHMARK_MAIN();
```

Compile and execute

```shell
$ g++ main.cc -std=c++11 -pthread -lbenchmark libmodel.so -o main
$ export LD_LIBRARY_PATH=/root/tf2.x/benchmark/
$ ./main
Running ./main
Run on (8 X 2200 MHz CPU s)
CPU Caches:
  L1 Data 32 KiB (x8)
  L1 Instruction 32 KiB (x8)
  L2 Unified 4096 KiB (x8)
Load Average: 0.00, 0.03, 0.05
---------------------------------------------------------------------------
Benchmark                                 Time             CPU   Iterations
---------------------------------------------------------------------------
BM_Cnn_Benchmark/iterations:1000    5840988 ns      5839765 ns         1000
```

# Step 5: JMH benchmark test for JNI

Main.java
```java
```