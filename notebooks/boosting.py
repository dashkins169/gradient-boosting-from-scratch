from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt

from typing import Optional


def score(clf, x, y):
    return roc_auc_score(y == 1, clf.predict_proba(x)[:, 1])


class Boosting:

    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 10,
        learning_rate: float = 0.1,
        
    ):
        self.base_model_class = base_model_class
        self.base_model_params: dict = {} if base_model_params is None else base_model_params

        self.n_estimators: int = n_estimators

        self.models: list = []
        self.gammas: list = []

        self.learning_rate: float = learning_rate

        self.history = defaultdict(list) # {"train_roc_auc": [], "train_loss": [], ...}

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: -y * self.sigmoid(-y * z)
        
    def partial_fit(self, X, y, train_predictions):
        resid = self.loss_derivative(y, train_predictions)
        model = self.base_model_class(**self.base_model_params)
        model.fit(X, -resid)
        new_pred = model.predict(X)
        gamma = self.find_optimal_gamma(y, train_predictions, new_pred)
        self.models.append(model)
        self.gammas.append(gamma * self.learning_rate)
        
    def fit(self, X_train, y_train, X_val=None, y_val=None, plot=False):
        """
        :param X_train: features array (train set)
        :param y_train: targets array (train set)
        :param X_val: features array (eval set)
        :param y_val: targets array (eval set)
        :param plot: bool 
        """
        train_predictions = np.zeros(y_train.shape[0]) 
    
        for _ in range(self.n_estimators):
            self.partial_fit(X_train, y_train, train_predictions) 
            new_train_pred = self.models[-1].predict(X_train)
            train_predictions += self.gammas[-1] * new_train_pred  
            train_loss = self.loss_fn(y_train, train_predictions)
            train_roc_auc = self.score(X_train, y_train)
            self.history['train_loss'].append(train_loss)
            self.history['train_roc_auc'].append(train_roc_auc)

        if plot:
            plt.plot(self.history['train_loss'], label='Train Loss')
            plt.plot(self.history['train_roc_auc'], label='Train ROC AUC')
            plt.legend()
            plt.show()
    

    def predict_proba(self, X):
        models_pred = np.sum(model.predict(X) * gamma for gamma, model in zip(self.gammas, self.models))
        return np.column_stack((1 - self.sigmoid(models_pred), self.sigmoid(models_pred)))


    def find_optimal_gamma(self, y, old_predictions, new_predictions) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X, y):
        return score(self, X, y)
        
    def plot_history(self, X_val, y_val):
     
        val_pred = self.predict_proba(X_val)[:, 1]  
        val_loss = self.loss_fn(y_val, val_pred)
        val_roc_auc = self.score(X_val, y_val)
        self.history['val_loss'].append(val_loss)
        self.history['val_roc_auc'].append(val_roc_auc)
