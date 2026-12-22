import numpy as np
from common import (load_data, accuracy, pct, species_to_family_map,
                    majority_vote, DecisionTree)


# Bagging - Bootstrap Aggregating.
class Bagging:
    def __init__(self, criterion, n_estimators=25, n_classes=10, seed=42):
        self.criterion = criterion
        self.T = n_estimators
        self.K = n_classes
        # ONE fresh RandomState(42) per ensemble model, used for ALL its randomness.
        self.rng = np.random.RandomState(seed)
        self.trees = []

    def fit(self, X, y):
        N = len(X)
        self.trees = []
        for _ in range(self.T):
            idx = self.rng.randint(0, N, size=N)       # bootstrap: indices with replacement
            # Unconstrained tree, all 22 features at every split (max_features=None).
            # X[idx], y[idx] is vectorised fancy indexing (no Python copy loop).
            tree = DecisionTree(self.criterion, max_depth=None, min_samples_split=2)
            tree.fit(X[idx], y[idx])                   # default weights 1/N
            self.trees.append(tree)
        return self

    def tree_predictions(self, X):
        """(T, n) matrix: row t = predictions of tree t."""
        return np.vstack([t.predict(X) for t in self.trees])

    def predict(self, X):
        return majority_vote(self.tree_predictions(X), self.K)   # ties -> smallest label


# ADABoost -> Multi-Class SAMME
class AdaBoostSAMME:
    def __init__(self, criterion, n_estimators=50, max_depth=3, n_classes=10):
        self.criterion = criterion
        self.T = n_estimators
        self.max_depth = max_depth
        self.K = n_classes
        self.trees, self.alphas = [], []

    def fit(self, X, y):
        N = len(X)
        w = np.full(N, 1.0 / N)                         # step 1: uniform weights
        self.trees, self.alphas = [], []
        self.default_class_ = int(np.bincount(y, minlength=self.K).argmax())  # fallback if nothing is kept

        for t in range(self.T):
            # step 2: weak learner (shallow tree) that HONOURS the sample weights
            tree = DecisionTree(self.criterion, max_depth=self.max_depth, min_samples_split=2)
            tree.fit(X, y, sample_weight=w)
            miss = (tree.predict(X) != y)               # boolean: which samples it gets wrong

            # step 3: weighted error (weights sum to 1 so this is already a fraction)
            eps = float(np.sum(w[miss]))
            eps = min(max(eps, 1e-10), 1 - 1e-10)       # clip to avoid log(0) / division by 0
            if eps >= 1 - 1.0 / self.K:                 # worse than random guessing
                print("   [AdaBoost %s] round %d: eps=%.4f >= 1-1/K -> discard learner, stop"
                      % (self.criterion, t + 1, eps))
                break

            # step 4: amount of say
            alpha = np.log((1 - eps) / eps) + np.log(self.K - 1)

            # step 5: up-weight the mistakes, then renormalise
            w = w * np.exp(alpha * miss)                # miss is 0/1 so only mistakes are scaled
            w = w / w.sum()

            self.trees.append(tree)
            self.alphas.append(alpha)
        return self

    def predict(self, X):
        n = len(X)
        scores = np.zeros((n, self.K))                  # scores[s, k] = sum of alphas voting for class k
        if len(self.trees) == 0:                        # degenerate case: no learner survived
            return np.full(n, self.default_class_)
        for tree, alpha in zip(self.trees, self.alphas):
            pred = tree.predict(X)
            scores[np.arange(n), pred] += alpha         # the tree's vote is worth alpha
        return np.argmax(scores, axis=1)                # step 6 (ties -> smallest label)


def main():
    D = load_data()
    Xtr, Xte = D["Xtr"], D["Xte"]
    ytr, yte = D["ysp_tr"], D["ysp_te"]
    K = len(D["species_names"])
    sp2fam = species_to_family_map(ytr, D["yfam_tr"], K)

    rows = {}
    for name, make in (("Bagging", lambda c: Bagging(c, 25, K)),
                       ("AdaBoost", lambda c: AdaBoostSAMME(c, 50, 3, K))):
        for crit in ("gini", "entropy"):
            print("Training %s (%s) ..." % (name, crit))
            model = make(crit).fit(Xtr, ytr)
            p_tr, p_te = model.predict(Xtr), model.predict(Xte)
            rows[(name, crit)] = (accuracy(ytr, p_tr), accuracy(yte, p_te),
                                  accuracy(D["yfam_te"], sp2fam[p_te]))   # derived family acc.

    # Single tree baseline (Part 1) for the comparison asked in Task 2.
    print("Training single-tree baselines ...")
    base = {}
    for crit in ("gini", "entropy"):
        t = DecisionTree(crit).fit(Xtr, ytr)
        base[crit] = accuracy(yte, t.predict(Xte))

    print("\n RESULTS MATRIX ROWS: 2a. Bagging / 2b. AdaBoost ")
    print("%-10s %-8s %9s %9s %12s" % ("Method", "Crit", "Train", "Test", "Family(test)"))
    for (name, crit), (a, b, c) in rows.items():
        print("%-10s %-8s %9s %9s %12s" % (name, crit, pct(a), pct(b), pct(c)))

    print("\n Task 2: test accuracy vs single tree ")
    for crit in ("gini", "entropy"):
        print("%-8s single=%s  bagging=%s  adaboost(depth3)=%s"
              % (crit, pct(base[crit]), pct(rows[("Bagging", crit)][1]), pct(rows[("AdaBoost", crit)][1])))

    # ---- Task 3: AdaBoost with decision STUMPS (max_depth=1) ----------------
    print("\n Task 3: AdaBoost depth-3 vs stumps (T=50), test accuracy ")
    for crit in ("gini", "entropy"):
        stump = AdaBoostSAMME(crit, 50, max_depth=1, n_classes=K).fit(Xtr, ytr)
        print("%-8s depth3=%s%%   stumps=%s%%   (stumps kept: %d of 50)"
              % (crit, pct(rows[("AdaBoost", crit)][1]), pct(accuracy(yte, stump.predict(Xte))),
                 len(stump.trees)))


if __name__ == "__main__":
    main()
