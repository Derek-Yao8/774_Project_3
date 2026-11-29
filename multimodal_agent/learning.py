"""Compatibility exports; implementations live in the stage modules."""
from .models import DualEncoder
from .trainer import encode, train_candidate
from .evaluation_metrics import retrieval, predict_metrics, selection_score
from .evaluation import downstream
