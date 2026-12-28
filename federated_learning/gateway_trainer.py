"""
PURPOSE: The work that happens INSIDE one gateway (hospital) during training.
WHY:     The records must stay in the gateway. Only totals with noise may leave it.
HOW:     In every round a gateway
         1. runs the shared model on its own records and finds the mistakes (gradients)
         2. clips each record, so that one record has only a small effect
         3. adds up the numbers per bin (this table is called a histogram)
         4. adds privacy noise
         flower_app.py then hides the result with SecAgg+ and sends it to the server.

VIVA: What leaves the gateway?
      Only tables of totals with noise. Never a record, a label or a patient value.
VIVA: What are gradient and hessian?
      Gradient: how wrong the model is, and in which direction.
      Hessian: how fast that mistake changes, so the model knows how big a step to take.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np

from federated_learning.bins import bin_column, bin_features
from federated_learning.privacy_noise import add_noise, clip_records
from federated_learning.tree_model import TreeNode, route_rows


class ClientTrainer:
    """PURPOSE: Keeps the private records of one gateway and makes its updates for the server."""

    def __init__(self, X: np.ndarray, y: np.ndarray, num_class: int, seed: Optional[int] = None):
        """
        INPUT: X - feature table, y - labels, num_class - 1 for Normal/Attack.
               seed - leave it as None. Then the noise comes from the operating system.
        WHY:   A known seed would let someone create the same noise and remove it.
               Only tests give a seed.
        """
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.num_class = int(num_class)
        self.random = np.random.default_rng(seed)

        self.n_bins = 0
        self.X_binned: Optional[np.ndarray] = None  # filled after round 1
        self.class_weights: Optional[np.ndarray] = None
        # Score of every record so far, before it is changed to a probability.
        self.raw_scores = np.zeros((len(self.X), self.num_class), dtype=np.float64)
        self.iterations_applied = 0

    @property
    def num_samples(self) -> int:
        return int(len(self.X))

    # ----- Round 1: help the server to choose the bin borders -----

    def fine_grid_counts(self, fine_edges: np.ndarray, noise_std: float) -> np.ndarray:
        """
        PURPOSE: Counts how many values fall in each fine bin, and adds noise.
        OUTPUT:  One row of counts per feature, plus a last row with the count of each label.
        """
        n_fine_bins = len(fine_edges) + 1
        n_features = self.X.shape[1]
        counts = np.zeros((n_features + 1, n_fine_bins), dtype=np.float64)
        for feature in range(n_features):
            bins = bin_column(self.X[:, feature], fine_edges)
            counts[feature] = np.bincount(bins, minlength=n_fine_bins)

        # The server uses the label counts to choose the starting score of the model.
        n_labels = max(2, self.num_class)
        counts[n_features, :n_labels] = np.bincount(self.y, minlength=n_labels)[:n_labels]
        return add_noise(counts, noise_std, self.random)

    def set_bin_edges(self, edges_per_feature: Sequence[np.ndarray], n_bins: int) -> None:
        """PURPOSE: Receives the final bin borders and changes all records to bin numbers."""
        self.n_bins = int(n_bins)
        self.X_binned = bin_features(self.X, edges_per_feature)

    def set_class_weights(self, weights: Optional[Sequence[float]]) -> None:
        """PURPOSE: Receives the class weights. Rare attack types count more (multiclass only)."""
        self.class_weights = None if weights is None else np.asarray(weights, dtype=np.float64)

    # ----- Every later round: make the totals for one tree level -----

    def sync_global_model(self, model_text: str, num_iterations: int, init_score: Sequence[float]) -> None:
        """
        PURPOSE: Runs the newest shared model on the local records to update their scores.
        HOW:     Only the trees that are new since the last call are run, which saves time.
        """
        if num_iterations == 0:
            self.raw_scores[:] = np.asarray(init_score, dtype=np.float64)[None, :]
            self.iterations_applied = 0
            return
        if num_iterations == self.iterations_applied:
            return

        if num_iterations < self.iterations_applied or self.iterations_applied == 0:
            # The first tree already contains the starting score, so begin again from 0.
            self.raw_scores[:] = 0.0
            self.iterations_applied = 0

        booster = lgb.Booster(model_str=model_text)
        new_scores = booster.predict(
            self.X,
            raw_score=True,
            start_iteration=self.iterations_applied,
            num_iteration=num_iterations - self.iterations_applied,
        )
        self.raw_scores += np.asarray(new_scores, dtype=np.float64).reshape(self.raw_scores.shape)
        self.iterations_applied = num_iterations

    def gradients(self, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        PURPOSE: Finds how wrong the model is on the chosen records.
        OUTPUT:  gradient and hessian, one row per record and one column per class.
        HOW:     gradient = predicted probability - real answer (0 or 1)
                 hessian  = probability x (1 - probability)
                 Example: real answer Attack (1), model says 0.3, gradient = 0.3 - 1 = -0.7.
        """
        scores = self.raw_scores[rows]
        labels = self.y[rows]
        if self.num_class == 1:
            # Sigmoid: changes a score to a probability between 0 and 1.
            probability = 1.0 / (1.0 + np.exp(-np.clip(scores, -35.0, 35.0)))
            answer = labels.reshape(-1, 1).astype(np.float64)
        else:
            # Softmax: changes the class scores to probabilities that add up to 1.
            scores = scores - scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probability = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            answer = np.zeros_like(probability)
            answer[np.arange(len(rows)), labels] = 1.0

        gradient = probability - answer
        hessian = probability * (1.0 - probability)
        if self.class_weights is not None:
            weight = self.class_weights[labels][:, None]
            gradient, hessian = gradient * weight, hessian * weight
        return gradient, hessian

    def level_histogram(
        self,
        trees: Sequence[TreeNode],
        depth: int,
        feature_subset: np.ndarray,
        sample_rate: float,
        clip_norm: float,
        noise_std: float,
    ) -> np.ndarray:
        """
        PURPOSE: Makes the update for one tree level. This is the only thing the server gets.
        INPUT:   trees          - the tree(s) being grown now (one per class)
                 depth          - the level to grow
                 feature_subset - the features used in this level
                 clip_norm      - the most that one record can change the totals
                 noise_std      - size of this gateway's noise
        OUTPUT:  Table with the shape (class, node, feature, bin, 2).
                 The last part is 0 = gradient total, 1 = 4 x hessian total.
        HOW:     choose records -> gradients -> clip -> add up per bin -> add noise
        """
        if self.X_binned is None:
            raise RuntimeError("Bin edges have not been received yet.")

        n_nodes = 2**depth
        histogram = np.zeros((self.num_class, n_nodes, len(feature_subset), self.n_bins, 2), dtype=np.float64)

        rows = self._choose_rows(sample_rate)
        if len(rows) > 0:
            gradient, hessian = self.gradients(rows)
            # The hessian is at most 0.25. Times 4 it has the same size range as the gradient,
            # so clipping and noise treat both fairly. The server divides by 4 again.
            gradient, scaled_hessian = clip_records(gradient, 4.0 * hessian, clip_norm)

            for class_id in range(self.num_class):
                node_of_row = route_rows(trees[class_id], self.X_binned[rows], depth)
                active = node_of_row >= 0
                cells = self._cell_numbers(node_of_row[active], rows[active], feature_subset)
                histogram[class_id, ..., 0] = self._add_up(cells, gradient[active, class_id], histogram.shape[1:4])
                histogram[class_id, ..., 1] = self._add_up(cells, scaled_hessian[active, class_id], histogram.shape[1:4])

        return add_noise(histogram, noise_std, self.random)

    def _choose_rows(self, sample_rate: float) -> np.ndarray:
        """PURPOSE: Picks the records for this round. With sample_rate 1.0 all records are used."""
        if sample_rate >= 1.0:
            return np.arange(self.num_samples, dtype=np.int64)
        return np.flatnonzero(self.random.random(self.num_samples) < sample_rate)

    def _cell_numbers(self, node_of_row: np.ndarray, rows: np.ndarray, feature_subset: np.ndarray) -> np.ndarray:
        """
        PURPOSE: Gives every (node, feature, bin) cell of the table one number.
        WHY:     Then NumPy can add up all records in one fast step, without Python loops.
        OUTPUT:  One row per record, one cell number per feature.
        """
        n_features = len(feature_subset)
        bins = self.X_binned[np.ix_(rows, feature_subset)].astype(np.int64)
        feature_number = np.arange(n_features, dtype=np.int64)[None, :]
        return (node_of_row[:, None] * n_features + feature_number) * self.n_bins + bins

    @staticmethod
    def _add_up(cells: np.ndarray, values: np.ndarray, table_shape: Tuple[int, ...]) -> np.ndarray:
        """PURPOSE: Adds each record's value to all of its cells. OUTPUT: table (node, feature, bin)."""
        n_features = cells.shape[1]
        totals = np.bincount(
            cells.ravel(), weights=np.repeat(values, n_features), minlength=int(np.prod(table_shape))
        )
        return totals.reshape(table_shape)
