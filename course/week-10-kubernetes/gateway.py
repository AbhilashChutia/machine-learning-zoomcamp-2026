#!/usr/bin/env python
# coding: utf-8

import grpc

import tensorflow as tf

from tensorflow_serving.apis import predict_pb2
from tensorflow_serving.apis import prediction_service_pb2_grpc
from keras_image_helper import create_preprocessor

host = "localhost:8500"

channel = grpc.insecure_channel(host)
stub = prediction_service_pb2_grpc.PredictionServiceStub(channel)

preprocessor = create_preprocessor("xception", target_size=(299, 299))

url = "http://bit.ly/mlbookcamp-pants"
X = preprocessor.from_url(url)


def np_to_protobuf(data):
    return tf.make_tensor_proto(data, shape=data.shape)


pb_request = predict_pb2.PredictRequest()

pb_request.model_spec.name = "clothing-model"
pb_request.model_spec.signature_name = "serving_default"

pb_request.inputs["input_31"].CopyFrom(np_to_protobuf(X))


# In[13]:


pb_request


# In[14]:


pb_response = stub.Predict(pb_request, timeout=10.0)


# In[15]:


pb_response


# In[20]:


preds = pb_response.outputs["dense_23"].float_val


# In[17]:


classes = [
    "dress",
    "hat",
    "longsleeve",
    "outwear",
    "pants",
    "shirt",
    "shoes",
    "shorts",
    "skirt",
    "t-shirt",
]


# In[21]:


dict(zip(classes, preds))
