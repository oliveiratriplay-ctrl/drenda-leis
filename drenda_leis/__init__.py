"""drenda-leis: o motor de descoberta de leis da Drenda One (sem LLM, sem rede, só numpy).

DrendaRegressor é a interface no padrão scikit-learn usada no SRBench."""
from .regressor import DrendaRegressor

__all__ = ["DrendaRegressor"]
__version__ = "0.1.0"
