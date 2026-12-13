from .lstm import LSTMModel
from .persistence import PersistenceModel
from .random_forest import RandomForestModel

MODELS = {"persistence": PersistenceModel, "rf": RandomForestModel, "lstm": LSTMModel}
