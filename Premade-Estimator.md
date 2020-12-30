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

[https://www.tensorflow.org/tutorials/estimator/premade](https://www.tensorflow.org/tutorials/estimator/premade)


```python
import tensorflow as tf
import pandas as pd

CSV_COLUMN_NAMES = ['SepalLength', 'SepalWidth', 'PetalLength', 'PetalWidth', 'Species']
SPECIES = ['Setosa', 'Versicolor', 'Virginica']

# data
train_path = tf.keras.utils.get_file(
    "iris_training.csv", "https://storage.googleapis.com/download.tensorflow.org/data/iris_training.csv")
test_path = tf.keras.utils.get_file(
    "iris_test.csv", "https://storage.googleapis.com/download.tensorflow.org/data/iris_test.csv")

train = pd.read_csv(train_path, names=CSV_COLUMN_NAMES, header=0)
test = pd.read_csv(test_path, names=CSV_COLUMN_NAMES, header=0)

train_y = train.pop('Species')
test_y = test.pop('Species')

# remove label
train.head()

def input_fn(features, labels, training=True, batch_size=256):
    """An input function for training or evaluating"""
    dataset = tf.data.Dataset.from_tensor_slices((dict(features), labels))

    if training:
        dataset = dataset.shuffle(1000).repeat()

    return dataset.batch(batch_size)

my_feature_columns = []
for key in train.keys():
    my_feature_columns.append(tf.feature_column.numeric_column(key=key))

# train model
classifier = tf.estimator.DNNClassifier(
    feature_columns=my_feature_columns,
    hidden_units=[30, 10],
    n_classes=3)

classifier.train(
    input_fn=lambda: input_fn(train, train_y, training=True),
    steps=5000)

serving_input_fn = tf.estimator.export.build_parsing_serving_input_receiver_fn(
  tf.feature_column.make_parse_example_spec(my_feature_columns))

classifier.export_saved_model("dnn_classifier", serving_input_fn)
```

Step 2: Convert Tensorflow model to ONNX model

```shell
$ python3 -m tf2onnx.convert --saved-model ./dnn_classifier/1609295648 --output dnn_classifier.onnx --opset 10
2020-12-29 19:23:01,705 - INFO - Using opset <onnx, 10>
Traceback (most recent call last):
  File "/root/miniconda3/lib/python3.8/runpy.py", line 194, in _run_module_as_main
    return _run_code(code, main_globals, None,
  File "/root/miniconda3/lib/python3.8/runpy.py", line 87, in _run_code
    exec(code, run_globals)
  File "/root/miniconda3/lib/python3.8/site-packages/tf2onnx/convert.py", line 188, in <module>
    main()
  File "/root/miniconda3/lib/python3.8/site-packages/tf2onnx/convert.py", line 156, in main
    g = process_tf_graph(tf_graph,
  File "/root/miniconda3/lib/python3.8/site-packages/tf2onnx/tfonnx.py", line 412, in process_tf_graph
    outputs_to_values, outputs_to_dtypes = compute_const_folding_using_tf(tf_graph, const_node_values, output_names)
  File "/root/miniconda3/lib/python3.8/site-packages/tf2onnx/tf_utils.py", line 188, in compute_const_folding_using_tf
    outputs_to_values[node.outputs[0].name] = get_tf_tensor_data(tensor)
  File "/root/miniconda3/lib/python3.8/site-packages/tf2onnx/tf_utils.py", line 71, in get_tf_tensor_data
    np_data = tensor_util.MakeNdarray(tensor)
  File "/root/miniconda3/lib/python3.8/site-packages/tensorflow/python/framework/tensor_util.py", line 602, in MakeNdarray
    return (np.frombuffer(tensor.tensor_content,
ValueError: cannot create an OBJECT array from memory buffer
```