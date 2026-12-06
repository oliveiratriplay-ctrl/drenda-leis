"""Interface scikit-learn para o motor de leis da Drenda One.

fit(X, y): procura a lei (lei.descobrir) dentro de max_time segundos.
Se a Drenda diz "não sei", o modelo vira a média do treino (um número só) e `sei_` fica False.
`sei_` só é True quando ela tem certeza ("sei": confere exata em medidas separadas). Com "acho" (achou com ruído
ou aproximação), `sei_` é False e `certeza_` diz "acho"; a fórmula continua em model_.
model_: a fórmula em texto compatível com sympy, com os nomes das colunas de X."""
import re

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from . import lei


class DrendaRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, max_time=30.0, time_budget=30.0, random_state=0):
        # max_time: limite dado de fora (o SRBench escreve aqui). time_budget: quanto a Drenda usa de fato
        # (os resultados publicados no relatório usaram 30 s). Ela usa o menor dos dois.
        self.max_time = max_time
        self.time_budget = time_budget
        self.random_state = random_state

    def fit(self, X, y):
        nomes_col = list(X.columns) if hasattr(X, "columns") else [f"x{i}" for i in range(np.asarray(X).shape[1])]
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.n_features_in_ = X.shape[1]
        self.feature_names_ = [str(c) for c in nomes_col]
        self._nomes = [f"v{i}" for i in range(X.shape[1])]
        semente = int(self.random_state) if self.random_state is not None else 0
        try:
            r = lei.descobrir(X, y, self._nomes, tempo=float(min(self.max_time, self.time_budget)), semente=semente % (2**32))
        except Exception as e:  # nunca derruba o teste: sem lei, fica a média
            r = {"estado": "ERRO", "motivo": repr(e)[:200]}
        self.resultado_ = {k: v for k, v in r.items() if isinstance(v, (str, int, float, bool)) or v is None}
        if r.get("estado") == "OK":
            self.formula_ = r["formula"]
            self.certeza_ = r.get("certeza", "acho")
            self.sei_ = self.certeza_ == "sei"
        else:
            self.formula_ = repr(float(np.mean(y)))
            self.certeza_ = "nao_sei"
            self.sei_ = False
        nomes = self.feature_names_
        s = re.sub(r"\bv(\d+)\b", lambda m: nomes[int(m[1])], self.formula_)
        self.model_ = s.replace("arcsin", "asin")
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        p = lei.avaliar(self.formula_, X, self._nomes)
        return np.nan_to_num(np.asarray(p, dtype=float) * np.ones(len(X)), nan=0.0, posinf=0.0, neginf=0.0)
