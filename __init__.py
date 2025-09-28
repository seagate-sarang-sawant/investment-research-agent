from collections import namedtuple
from .base import BaseModel
from .cnn import CNNModel
from .rnn import RNNModel
from .transformer import TransformerModel

ModelType = namedtuple("ModelType", ["name", "model_class"])
