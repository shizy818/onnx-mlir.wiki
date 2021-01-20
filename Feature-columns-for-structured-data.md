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
https://tensorflow.google.cn/tutorials/structured_data/feature_columns?hl=zh_cn


```python

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import feature_column
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

URL = 'http://storage.googleapis.com/download.tensorflow.org/data/heart.csv'
dataframe = pd.read_csv(URL)
dataframe.head()

#### 将 dataframe 拆分为训练、验证和测试集 ####
train, test = train_test_split(dataframe, test_size=0.2)
train, val = train_test_split(train, test_size=0.2)
print(len(train), 'train examples')
print(len(val), 'validation examples')
print(len(test), 'test examples')

#### 用 tf.data 创建输入流水线 ####
def df_to_dataset(dataframe, shuffle=True, batch_size=32):
  dataframe = dataframe.copy()
  labels = dataframe.pop('target')
  ds = tf.data.Dataset.from_tensor_slices((dict(dataframe), labels))
  if shuffle:
    ds = ds.shuffle(buffer_size=len(dataframe))
  ds = ds.batch(batch_size)
  return ds

batch_size = 5 # 小批量大小用于演示
train_ds = df_to_dataset(train, batch_size=batch_size)
val_ds = df_to_dataset(val, shuffle=False, batch_size=batch_size)
test_ds = df_to_dataset(test, shuffle=False, batch_size=batch_size)

#### 构造特征列 ####
feature_columns = []

# 数值列
for header in ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'slope', 'ca']:
  feature_columns.append(feature_column.numeric_column(header))

# 分桶列
age = feature_column.numeric_column("age")
age_buckets = feature_column.bucketized_column(age, boundaries=[18, 25, 30, 35, 40, 45, 50, 55, 60, 65])
feature_columns.append(age_buckets)

# 分类列
thal = feature_column.categorical_column_with_vocabulary_list(
      'thal', ['fixed', 'normal', 'reversible'])
thal_one_hot = feature_column.indicator_column(thal)
feature_columns.append(thal_one_hot)

# 嵌入列
thal_embedding = feature_column.embedding_column(thal, dimension=8)
feature_columns.append(thal_embedding)

# 组合列
crossed_feature = feature_column.crossed_column([age_buckets, thal], hash_bucket_size=1000)
crossed_feature = feature_column.indicator_column(crossed_feature)
feature_columns.append(crossed_feature)

#### 建立一个新的特征层 ####
feature_layer = tf.keras.layers.DenseFeatures(feature_columns)

#### 创建，编译和训练模型 ####
model = tf.keras.Sequential([
  feature_layer,
  layers.Dense(128, activation='relu'),
  layers.Dense(128, activation='relu'),
  layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'],
              run_eagerly=True)

model.fit(train_ds,
          validation_data=val_ds,
          epochs=5)

```

# Step2: Convert to onnx model

```python

import os
from tensorflow.keras.models import load_model 
os.environ['TF_KERAS'] = '1'
import keras2onnx
import onnx

# convert to ONNX
onnx_model = keras2onnx.convert_keras(model, model.name)

```

Failed with: 

```python
InvalidArgumentError                      Traceback (most recent call last)
<ipython-input-7-d798167e09b7> in <module>
      7 
      8 # convert to ONNX
----> 9 onnx_model = keras2onnx.convert_keras(model, model.name)

~/anaconda3/lib/python3.7/site-packages/keras2onnx/main.py in convert_keras(model, name, doc_string, target_opset, channel_first_inputs, debug_mode, custom_op_conversions)
     60     output_dict = {}
     61     if is_tf2 and is_tf_keras:
---> 62         tf_graph = build_layer_output_from_model(model, output_dict, input_names, output_names)
     63     else:
     64         tf_graph = model.outputs[0].graph if is_tf2 else keras.backend.get_session().graph

~/anaconda3/lib/python3.7/site-packages/keras2onnx/_parser_tf.py in build_layer_output_from_model(model, output_dict, input_names, output_names)
    300     if is_subclassing(model):
    301         tf.compat.v1.enable_tensor_equality()  # re-enable tensor tensor equality for subclassing model.
--> 302         return extract_outputs_from_subclassing_model(model, output_dict, input_names, output_names)
    303     else:
    304         graph = model.outputs[0].graph

~/anaconda3/lib/python3.7/site-packages/keras2onnx/_parser_tf.py in extract_outputs_from_subclassing_model(model, output_dict, input_names, output_names)
    262     output_dict.update(build_layer_outputs(model, concrete_func.graph, concrete_func.outputs))
    263     graph_def, converted_input_indices = _convert_to_constants(
--> 264         concrete_func, lower_control_flow=True)
    265     input_tensors = concrete_func.graph.internal_captures
    266     converted_inputs = object_identity.ObjectIdentitySet(

~/anaconda3/lib/python3.7/site-packages/keras2onnx/_graph_cvt.py in convert_variables_to_constants_v2(func, lower_control_flow)
    435 
    436   # Get mapping from node name to variable value.
--> 437   tensor_data = _get_tensor_data(func)
    438 
    439   # Get mapping from function name to argument types.

~/anaconda3/lib/python3.7/site-packages/keras2onnx/_graph_cvt.py in _get_tensor_data(func)
    207       data = map_index_to_variable[idx].numpy()
    208     else:
--> 209       data = val_tensor.numpy()
    210     tensor_data[tensor_name] = {
    211         "data": data,

~/anaconda3/lib/python3.7/site-packages/tensorflow/python/framework/ops.py in numpy(self)
   1061     """
   1062     # TODO(slebedev): Consider avoiding a copy for non-CPU or remote tensors.
-> 1063     maybe_arr = self._numpy()  # pylint: disable=protected-access
   1064     return maybe_arr.copy() if isinstance(maybe_arr, np.ndarray) else maybe_arr
   1065 

~/anaconda3/lib/python3.7/site-packages/tensorflow/python/framework/ops.py in _numpy(self)
   1029       return self._numpy_internal()
   1030     except core._NotOkStatusException as e:  # pylint: disable=protected-access
-> 1031       six.raise_from(core._status_to_exception(e.code, e.message), None)  # pylint: disable=protected-access
   1032 
   1033   @property

~/anaconda3/lib/python3.7/site-packages/six.py in raise_from(value, from_value)

InvalidArgumentError: Cannot convert a Tensor of dtype resource to a NumPy array.
```