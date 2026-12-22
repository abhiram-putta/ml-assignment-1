import numpy as np
from common import (load_data, accuracy, pct, species_to_family_map, DecisionTree)


# Run all Sanity checks
def sanity_checks():
    print("Sanity checks")
    tmp = DecisionTree("gini")        # we only borrow its _impurity method

    # (a) class counts (3,3): Gini must be 0.5, entropy must be 1 bit.
    counts, tot = np.array([[3.0, 3.0]]), np.array([6.0])
    g = tmp._impurity(counts, tot)[0]
    tmp.criterion = "entropy"
    h = tmp._impurity(counts, tot)[0]
    print("(a) G=%.4f (want 0.5)  H=%.4f (want 1.0)" % (g, h))
    assert abs(g - 0.5) < 1e-12 and abs(h - 1.0) < 1e-12

    # (b) X=[1,2,3,4], y=[0,0,1,1]: a single split at t=2.5, gain 1 (entropy), accuracy 1.
    X = np.array([[1.], [2.], [3.], [4.]])
    y = np.array([0, 0, 1, 1])
    t = DecisionTree("entropy").fit(X, y)
    print("(b) root threshold=%.2f (want 2.5), gain=%.4f (want 1), nodes=%d (want 3: 1 split + 2 leaves),"
          " train acc=%.2f" % (t.threshold_[0], t.gain_[0], t.n_nodes(), accuracy(y, t.predict(X))))
    assert t.threshold_[0] == 2.5 and abs(t.gain_[0] - 1) < 1e-12 and t.n_nodes() == 3

    # (c) three IDENTICAL samples, labels [0,0,1], weights [.1,.1,.8]:
    #     no threshold can separate identical points, so the tree is one leaf,
    #     and the weighted majority is class 1 (0.8 > 0.2) although class 0 has MORE samples.
    X = np.array([[5.], [5.], [5.]])
    t = DecisionTree("gini").fit(X, np.array([0, 0, 1]), sample_weight=np.array([.1, .1, .8]))
    print("(c) prediction=%s (want 1), nodes=%d (want 1)" % (t.predict(X)[0], t.n_nodes()))
    assert t.predict(X)[0] == 1 and t.n_nodes() == 1

    # (d) a pure node / single-class data must not crash: the tree is one leaf.
    t = DecisionTree("entropy").fit(np.random.RandomState(0).randn(10, 3), np.zeros(10, dtype=int))
    print("(d) single-class data -> nodes=%d (want 1), predicts %s" % (t.n_nodes(), set(t.predict(np.zeros((2, 3))))))
    assert t.n_nodes() == 1
    print("All sanity checks passed.\n")


def main():
    sanity_checks()
    D = load_data()
    Xtr, Xte = D["Xtr"], D["Xte"]
    ytr, yte = D["ysp_tr"], D["ysp_te"]
    n_species = len(D["species_names"])

    # species -> family lookup, learned from the TRAINING data only.
    sp2fam = species_to_family_map(ytr, D["yfam_tr"], n_species)

    results = {}
    for crit in ("gini", "entropy"):
        # ---- Task 1: unconstrained tree, min_samples_split=2 (Table 1) ----------
        tree = DecisionTree(crit, max_depth=None, min_samples_split=2).fit(Xtr, ytr)
        p_tr, p_te = tree.predict(Xtr), tree.predict(Xte)
        tr_acc, te_acc = accuracy(ytr, p_tr), accuracy(yte, p_te)

        # ---- Task 2: derived family accuracy ------------------------------------
        # predicted species -> its family via the lookup table (numpy fancy indexing)
        fam_acc = accuracy(D["yfam_te"], sp2fam[p_te])
        results[crit] = (tr_acc, te_acc, fam_acc)

        print("%s | nodes=%d leaves=%d" % (crit.upper(), tree.n_nodes(), tree.n_leaves()))
        print("Species train acc: %s%%   test acc: %s%%   derived family test acc: %s%%"
              % (pct(tr_acc), pct(te_acc), pct(fam_acc)))

        # ---- Task 3: max_depth sweep (for understanding only) -------------------
        # Shallow trees = high bias (too simple, underfit).
        # Deep trees   = low bias but high variance (memorise training data).
        print("max_depth sweep (%s):" % crit)
        print("  depth   train%   test%")
        for md in [1, 2, 3, 5, 8, 12, None]:
            t = DecisionTree(crit, max_depth=md, min_samples_split=2).fit(Xtr, ytr)
            print("  %5s  %6s  %6s" % (md, pct(accuracy(ytr, t.predict(Xtr))),
                                       pct(accuracy(yte, t.predict(Xte)))))
        print()

    print(" RESULTS MATRIX ROWS: 1. Single Decision Tree ")
    print("%-10s %9s %9s %12s" % ("Criterion", "Train", "Test", "Family(test)"))
    for crit in ("gini", "entropy"):
        a, b, c = results[crit]
        print("%-10s %9s %9s %12s" % (crit, pct(a), pct(b), pct(c)))


if __name__ == "__main__":
    main()
