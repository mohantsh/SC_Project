# Config: all the settings of the network in one place.
#
# Example:
#   config = Config(layer_sizes=[4, 8, 3])
#   means: 4 inputs -> 8 hidden neurons -> 3 outputs


class Config:
    def __init__(self,
                 layer_sizes=[4, 8, 3],        # [inputs, hidden..., outputs]
                 hidden_activation="relu",     # relu, sigmoid or tanh
                 output_activation="softmax",  # softmax (classes) or linear (numbers)
                 learning_rate=0.01,
                 epochs=100,
                 batch_size=32,
                 seed=42):                     # same seed = same starting weights
        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def to_dict(self):
        # Used when saving the model to a JSON file
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d):
        # Used when loading a model, or when the GA gives us settings as a dict
        return Config(**d)
