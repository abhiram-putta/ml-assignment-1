import numpy as np
from common import (load_data, accuracy, pct, species_to_family_map,
                    majority_vote, DecisionTree)
from part2_bagging_boosting import Bagging     # reused for the comparison / agreement extra


class RandomForest:
   # Essentially, only a few of all attributes available at each node. Helps diversify. 
    def __init__(self, n_estimators=50, criterion="gini", max_features=None,
                 n_classes=10, seed=42):
        self.T = n_estimators
        self.criterion = criterion
        self.max_features = max_features       # None -> floor(sqrt(d)) decided in fit
        self.K = n_classes
        self.rng = np.random.RandomState(seed)  # one RandomState(42) per forest
        self.trees = []

    def fit(self, X, y):
        N, d = X.shape
        m = self.max_features if self.max_features is not None else int(np.floor(np.sqrt(d)))
        self.m_ = m                            # floor(sqrt(22)) = 4
        self.trees = []
        for _ in range(self.T):
            idx = self.rng.randint(0, N, size=N)          # bootstrap sample (with replacement)
            # The tree receives the SAME rng and draws rng.choice(d, m, replace=False)
            # inside every node (see DecisionTree._best_split) -- NOT once per tree.
            tree = DecisionTree(self.criterion, max_depth=None, min_samples_split=2,
                                max_features=m, rng=self.rng)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def tree_predictions(self, X):
        return np.vstack([t.predict(X) for t in self.trees])    # (T, n)

    def predict(self, X):
        return majority_vote(self.tree_predictions(X), self.K)


def mean_pairwise_agreement(P):
    # Average of pairs where different trees compute same prediction. Average over it all.
    T = P.shape[0]
    vals = [np.mean(P[a] == P[b]) for a in range(T) for b in range(a + 1, T)]
    return float(np.mean(vals))


def main():
    D = load_data()
    Xtr, Xte = D["Xtr"], D["Xte"]
    ytr, yte = D["ysp_tr"], D["ysp_te"]
    K = len(D["species_names"])
    sp2fam = species_to_family_map(ytr, D["yfam_tr"], K)

    rf_rows, comp = {}, {}
    for crit in ("gini", "entropy"):
        print("Training Random Forest (%s) ..." % crit)
        rf = RandomForest(50, crit, None, K).fit(Xtr, ytr)
        p_tr, p_te = rf.predict(Xtr), rf.predict(Xte)
        rf_rows[crit] = (accuracy(ytr, p_tr), accuracy(yte, p_te),
                         accuracy(D["yfam_te"], sp2fam[p_te]))

        # --- comparison models + the extra pairwise-agreement experiment ---
        single = DecisionTree(crit).fit(Xtr, ytr)
        bag = Bagging(crit, 25, K).fit(Xtr, ytr)
        comp[crit] = dict(
            single=accuracy(yte, single.predict(Xte)),
            bag=accuracy(yte, bag.predict(Xte)),
            agree_bag=mean_pairwise_agreement(bag.tree_predictions(Xte)),
            agree_rf=mean_pairwise_agreement(rf.tree_predictions(Xte)),
            m=rf.m_)

    print("\nRESULTS MATRIX ROWS: 3. Random Forest (m=%d features per split)" % comp["gini"]["m"])
    print("%-10s %9s %9s %12s" % ("Criterion", "Train", "Test", "Family(test)"))
    for crit in ("gini", "entropy"):
        a, b, c = rf_rows[crit]
        print("%-10s %9s %9s %12s" % (crit, pct(a), pct(b), pct(c)))

    print("\nTask 2: test accuracy comparison ")
    for crit in ("gini", "entropy"):
        c = comp[crit]
        print("%-8s single=%s  bagging=%s  random forest=%s"
              % (crit, pct(c["single"]), pct(c["bag"]), pct(rf_rows[crit][1])))

    print("\n=== Extra: mean pairwise agreement of individual trees (test set) ===")
    for crit in ("gini", "entropy"):
        c = comp[crit]
        print("%-8s bagging=%s%%   random forest=%s%%   -> forest agreement %s"
              % (crit, pct(c["agree_bag"]), pct(c["agree_rf"]),
                 "LOWER (trees are more decorrelated)" if c["agree_rf"] < c["agree_bag"]
                 else "not lower"))


if __name__ == "__main__":
    main()
