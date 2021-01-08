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

![CNN ONNX](https://github.com/shizy818/onnx-mlir/blob/wiki/rnn_onnx.png)

# Step 3: Compile to ONNX-MLIR binary model

```shell
$ onnx-mlir --EmitJNI cnn.onnx
JNI archive cnn.jar has been compiled.
```

# Step 4: Google benchmark test for C

Project structure:
```
c-benchmark
  |-- libmodel.so
  |-- main.cc
```

1. Extract `libmodel.so` from `cnn.jar`
```
$ unzip -j cnn.jar libmodel.so
```

2. Copy OMTensor.h & OMtensorList.h to `/usr/local/include/onnx-mlir/Runtime/`. I don't know why those header files are not copied during onnx-mlir `make install`, but test case should requires them.

```
$ cp /root/github/onnx-mlir/include/onnx-mlir/Runtime/OMT* /usr/local/include/onnx-mlir/Runtime/
```

3. main.cc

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

4. Compile and execute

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

Project structure:
```
java-benchmark
  |-- cnn.jar
  |-- pom.xml
  |-- my-repo
    |-- org
      |-- benchmark
        |-- cnn
  |-- src
    |-- main
      |-- java
        |-- org
          |-- sample
            |-- Main.java
```

1. local maven repository for rnn.jar

```shell
$ mkdir java-benchmark && cd java-benchmark
$ mvn deploy:deploy-file -Dfile=./cnn.jar -DgroupId=org.benchmark -DartifactId=cnn -Dversion=1.0 \
    -Dpackaging=jar -Durl=file:./my-repo/ -DrepositoryId=maven-repository -DupdateReleaseInfo=true
```

2. pom.xml

```xml
<project xmlns="http://maven.apache.org/POM/4.0.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>org.sample</groupId>
    <artifactId>java-benchmark</artifactId>
    <version>1.0</version>
    <packaging>jar</packaging>

    <name>JMH benchmark sample: Java</name>

    <!--
       This is the demo/sample template build script for building Java benchmarks with JMH.
       Edit as needed.
    -->

    <repositories>
        <repository>
            <id>my-repo</id>
            <url>file://${project.basedir}/my-repo</url>
        </repository>
    </repositories>

    <dependencies>
        <dependency>
            <groupId>org.openjdk.jmh</groupId>
            <artifactId>jmh-core</artifactId>
            <version>${jmh.version}</version>
        </dependency>
        <dependency>
            <groupId>org.openjdk.jmh</groupId>
            <artifactId>jmh-generator-annprocess</artifactId>
            <version>${jmh.version}</version>
            <scope>provided</scope>
        </dependency>
        <dependency>
            <groupId>org.benchmark</groupId>
            <artifactId>cnn</artifactId>
            <version>1.0</version>
        </dependency>
    </dependencies>

    <properties>
        <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>

        <!--
            JMH version to use with this project.
          -->
        <jmh.version>1.27</jmh.version>

        <!--
            Java source/target to use for compilation.
          -->
        <javac.target>1.8</javac.target>

        <!--
            Name of the benchmark Uber-JAR to generate.
          -->
        <uberjar.name>benchmarks</uberjar.name>
    </properties>

    <build>
        <plugins>
            <!-- <plugin>
                <groupId>org.apache.maven.plugins</groupId>
                <artifactId>maven-compiler-plugin</artifactId>
                <version>3.8.0</version>
                <configuration>
                    <compilerVersion>${javac.target}</compilerVersion>
                    <source>${javac.target}</source>
                    <target>${javac.target}</target>
                </configuration>
            </plugin> -->
            <plugin>
                <groupId>org.apache.maven.plugins</groupId>
                <artifactId>maven-shade-plugin</artifactId>
                <version>3.2.1</version>
                <executions>
                    <execution>
                        <phase>package</phase>
                        <goals>
                            <goal>shade</goal>
                        </goals>
                        <configuration>
                            <finalName>${uberjar.name}</finalName>
                            <transformers>
                                <transformer implementation="org.apache.maven.plugins.shade.resource.ManifestResourceTransformer">
                                    <mainClass>org.openjdk.jmh.Main</mainClass>
                                </transformer>
                                <transformer implementation="org.apache.maven.plugins.shade.resource.ServicesResourceTransformer"/>
                            </transformers>
                            <filters>
                                <filter>
                                    <artifact>*:*</artifact>
                                    <excludes>
                                        <exclude>META-INF/*.SF</exclude>
                                        <exclude>META-INF/*.DSA</exclude>
                                        <exclude>META-INF/*.RSA</exclude>
                                    </excludes>
                                </filter>
                            </filters>
                        </configuration>
                    </execution>
                </executions>
            </plugin>
        </plugins>
        <pluginManagement>
            <plugins>
                <plugin>
                    <artifactId>maven-clean-plugin</artifactId>
                    <version>2.5</version>
                </plugin>
                <plugin>
                    <artifactId>maven-deploy-plugin</artifactId>
                    <version>2.8.1</version>
                </plugin>
                <plugin>
                    <artifactId>maven-install-plugin</artifactId>
                    <version>2.5.1</version>
                </plugin>
                <plugin>
                    <artifactId>maven-jar-plugin</artifactId>
                    <version>2.4</version>
                </plugin>
                <plugin>
                    <artifactId>maven-javadoc-plugin</artifactId>
                    <version>2.9.1</version>
                </plugin>
                <plugin>
                    <artifactId>maven-resources-plugin</artifactId>
                    <version>2.6</version>
                </plugin>
                <plugin>
                    <artifactId>maven-site-plugin</artifactId>
                    <version>3.3</version>
                </plugin>
                <plugin>
                    <artifactId>maven-source-plugin</artifactId>
                    <version>2.2.1</version>
                </plugin>
                <plugin>
                    <artifactId>maven-surefire-plugin</artifactId>
                    <version>2.17</version>
                </plugin>
            </plugins>
        </pluginManagement>
    </build>

</project>

```

3. src/main/java/org/sample/Main.java

```java
package org.sample;

import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.runner.Runner;
import org.openjdk.jmh.runner.RunnerException;
import org.openjdk.jmh.runner.options.Options;
import org.openjdk.jmh.runner.options.OptionsBuilder;

import com.ibm.onnxmlir.*;
import java.util.Arrays;
import java.util.concurrent.TimeUnit;

@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@State(Scope.Benchmark)
@Fork(1)
@Warmup(iterations = 1)
@Measurement(iterations = 5)
public class Main {
    private OMTensorList inputs;

    @Setup(Level.Trial)
    public void init() {
        long[] shape = new long[] {1, 32, 32, 3};     // NHWC
        int sz = 1 * 32 * 32 * 3;
        float[] x1Data = new float[sz];
        for(int i = 0; i < sz; i++)
            x1Data[i] = 0.5f;

        OMTensor[] omts = new OMTensor[1];
        omts[0] = new OMTensor(x1Data, shape);
        inputs = new OMTensorList(omts);
    }

    @Benchmark
    public void run_main_graph() {
        OMTensorList outputs = DynEntryPoint.main_graph(inputs);

        // System.out.println(Arrays.toString(outputs.getOmtByIndex(0).getShape()));
    }
}
```

4. Compile and execute

```shell
$ mvn clean package
$ java -jar target/benchmarks.jar
Result "org.sample.Main.run_main_graph":
  5776447.288 ±(99.9%) 269664.943 ns/op [Average]
  (min, avg, max) = (5703794.257, 5776447.288, 5865072.441), stdev = 70031.129
  CI (99.9%): [5506782.345, 6046112.231] (assumes normal distribution)

Benchmark            Mode  Cnt        Score        Error  Units
Main.run_main_graph  avgt    5  5776447.288 ± 269664.943  ns/op
```

# Step 6: ONNX Runtime benchmark for Python

1. onnxrt-benchmark.py

```python
import onnxruntime as rt
import numpy as np

# input value (batch_size, seq_length, input_size)
x_val = np.random.rand(1, 32, 32, 3).astype(np.float32, copy=False)

# load lstm onnx model
sess = rt.InferenceSession("./cnn.onnx")
input_name = sess.get_inputs()[0].name
label_name = sess.get_outputs()[0].name


def predict(input):
    sess.run([label_name], {input_name: input})[0]

def test_inference(benchmark):
    benchmark.pedantic(predict, kwargs={"input": x_val}, rounds=1000)
```

2. Execute

```shell
$ py.test onnxrt-benchmark.py
--------------------------------------------------- benchmark: 1 tests --------------------------------------------------
Name (time in us)         Min       Max      Mean   StdDev    Median      IQR  Outliers  OPS (Kops/s)  Rounds  Iterations
-------------------------------------------------------------------------------------------------------------------------
test_inference        98.2657  455.7823  112.6780  16.7117  110.1021  11.7151     59;46        8.8748    1000           1
-------------------------------------------------------------------------------------------------------------------------
```

# Step 7: ONNX Runtime benchmark for C

Project structure:
```
onnxrt-benchmark
  |-- cnn.onnx
  |-- CMakeLists.txt
  |-- main.cc
  |-- third_party
    |-- google-benchmark
    |-- onnxruntime
```

1. clone third_party project

```shell
$ mkdir onnxrt-benchmark && cd onnxrt-benchmark
$ mkdir third_party && cd third_party
$ git clone https://github.com/tjingrant/google-benchmark.git
$ git clone --recursive -b v1.5.3 https://github.com/microsoft/onnxruntime.git
```

2. CMakeList.txt

```
cmake_minimum_required(VERSION 3.3)
cmake_policy(SET CMP0023 NEW)
project(onnx-cc)

option(onnxruntime_BUILD_UNIT_TESTS "Build ONNXRuntime unit tests" OFF)
option(BENCHMARK_ENABLE_TESTING "Enable testing of the benchmark library." OFF)

include_directories(third_party/onnxruntime/include)
add_subdirectory(third_party/onnxruntime/cmake)

include_directories(third_party/google-benchmark/include)
add_subdirectory(third_party/google-benchmark)

# Set CMAKE_CXX_STANDARD.
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -Wall -march=native -ldl")

find_package(Threads REQUIRED)

add_executable(main main.cc)
target_link_libraries(main
                      onnxruntime_session
                      onnxruntime_optimizer
                      onnxruntime_providers
                      onnxruntime_util
                      onnxruntime_framework
                      onnxruntime_util
                      onnxruntime_graph
                      onnxruntime_common
                      onnxruntime_mlas
                      onnx
                      onnx_proto
                      nsync_cpp
                      gsl
                      re2
                      libprotobuf
                      benchmark
                      ${CMAKE_THREAD_LIBS_INIT})
TARGET_LINK_LIBRARIES(main dl)
```

3. main.cc

```cpp
// Copyright(c) Microsoft Corporation.All rights reserved.
// Licensed under the MIT License.
//

#include <assert.h>
#include <vector>
#include <onnxruntime/core/session/onnxruntime_cxx_api.h>
#include <benchmark/benchmark.h>

static void BM_Predict(benchmark::State& state) {
  // Perform setup here

  //*************************************************************************
  // initialize  enviroment...one enviroment per process
  // enviroment maintains thread pools and other state info
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "test");

  // initialize session options if needed
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1);

  // If onnxruntime.dll is built with CUDA enabled, we can uncomment out this line to use CUDA for this
  // session (we also need to include cuda_provider_factory.h above which defines it)
  // #include "cuda_provider_factory.h"
  // OrtSessionOptionsAppendExecutionProvider_CUDA(session_options, 1);

  // Sets graph optimization level
  // Available levels are
  // ORT_DISABLE_ALL -> To disable all optimizations
  // ORT_ENABLE_BASIC -> To enable basic optimizations (Such as redundant node removals)
  // ORT_ENABLE_EXTENDED -> To enable extended optimizations (Includes level 1 + more complex optimizations like node fusions)
  // ORT_ENABLE_ALL -> To Enable All possible opitmizations
  session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

  //*************************************************************************
  // create session and load model into memory
  // using squeezenet version 1.3
  // URL = https://github.com/onnx/models/tree/master/squeezenet
#ifdef _WIN32
  const wchar_t* model_path = L"cnn.onnx";
#else
  const char* model_path = "cnn.onnx";
#endif

  // printf("Using Onnxruntime C++ API\n");
  Ort::Session session(env, model_path, session_options);

  //*************************************************************************
  // print model input layer (node names, types, shape etc.)
  Ort::AllocatorWithDefaultOptions allocator;

  // print number of model input nodes
  size_t num_input_nodes = session.GetInputCount();
  std::vector<const char*> input_node_names(num_input_nodes);
  std::vector<int64_t> input_node_dims;  // simplify... this model has only 1 input node {16, 10, 512}.
                                         // Otherwise need vector<vector<>>

  // printf("Number of inputs = %zu\n", num_input_nodes);

  // iterate over all input nodes
  for (int i = 0; i < num_input_nodes; i++) {
    // print input node names
    char* input_name = session.GetInputName(i, allocator);
    input_node_names[i] = input_name;

    // input node types
    Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
    auto tensor_info = type_info.GetTensorTypeAndShapeInfo();

    // input shapes/dims
    input_node_dims = tensor_info.GetShape();
  }

  //*************************************************************************
  // Similar operations to get output node information.
  // Use OrtSessionGetOutputCount(), OrtSessionGetOutputName()
  // OrtSessionGetOutputTypeInfo() as shown above.

  //*************************************************************************
  // Score the model using sample data, and inspect values

  size_t input_tensor_size = 1 * 32 * 32 * 3;  // simplify ... using known dim values to calculate size
                                             // use OrtGetTensorShapeElementCount() to get official size!
  std::vector<int64_t> input_tensor_shape = {1, 32, 32, 3};

  std::vector<float> input_tensor_values(input_tensor_size);
  std::vector<const char*> output_node_names = {"dense_1"};

  // initialize input data with values in [0.0, 1.0]
  for (unsigned int i = 0; i < input_tensor_size; i++)
    input_tensor_values[i] = (float)i / (input_tensor_size + 1);

  // create input tensor object from data values
  auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_size, input_tensor_shape.data(), 4);
  assert(input_tensor.IsTensor());

  for (auto _ : state) {
    // This code gets timed
    auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_node_names.data(), &input_tensor, 1, output_node_names.data(), 1);
    assert(output_tensors.size() == 1 && output_tensors.front().IsTensor());
  }
}

// Register the function as a benchmark
BENCHMARK(BM_Predict);

// Run the benchmark
BENCHMARK_MAIN();
```

4. Compile and execute

```shell
$ cmake . && make -j8
$ ./main
Running ./main
Run on (8 X 2200 MHz CPU s)
CPU Caches:
  L1 Data 32K (x8)
  L1 Instruction 32K (x8)
  L2 Unified 4096K (x8)
Load Average: 4.48, 4.70, 2.47
------------------------------------------------------
Benchmark           Time             CPU   Iterations
------------------------------------------------------
BM_Predict     320822 ns       320735 ns         1944
```

| Platform  | Batch size    | onnx-mlir C | onnx-mlir JNI | onnxrt python | onnxrt C |
| --------- | ------------- | ----------- | ------------- | ------------- | -------- |
| x86       | 1             | 5840us      | 5776us        | 112us         | 320us    |