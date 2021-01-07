| Operator     |   Error msg   |
| ------------ | ------------- |
| Clip         | onnx.Clip: inferShapes() not implemented |
| Dropout      | 'onnx.Dropout' op operand #0 must be tensor of 16-bit float values or tensor of 32-bit float values or tensor of 64-bit float values or memref of any type values, but got 'none' |
| Identity     | 'onnx.Identity' op operand #0 must be tensor of 8-bit unsigned integer values or tensor of 16-bit unsigned integer values or ... |
| If           | 'onnx.If' op result #0 must be tensor of 8-bit unsigned integer values or tensor of 16-bit unsigned integer values or ... |
| InstanceNorm | onnx.InstanceNormalization: inferShapes() not implemented |
| LRN          | onnx.LRN: inferShapes() not implemented |
| Min          | 'onnx.Min' op operand #0 must be tensor of 16-bit float values or tensor of 32-bit float values or tensor of 64-bit float values or memref of any type values, but got 'tensor<*xi64>' |
| NonZero      | onnx.NonZero: inferShapes() not implemented |
| Resize       | onnx.Resize: inferShapes() not implemented |
| Upsample     | onnx.Upsample: inferShapes() not implemented |