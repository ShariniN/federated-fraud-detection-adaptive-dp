"""ClientApp shim: each SuperNode is one simulated bank; training code lives in src/federated."""
import os
import sys

from flwr.app import Context, Message
from flwr.clientapp import ClientApp

app = ClientApp()


def _engine(msg: Message):
    root = os.path.abspath(str(msg.content['config']['project_root']))
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.federated import flower_engine
    return flower_engine


@app.train()
def train(msg: Message, context: Context) -> Message:
    return _engine(msg).client_train(msg, context)


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    return _engine(msg).client_evaluate(msg, context)
