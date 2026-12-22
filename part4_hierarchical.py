import numpy as np
from common import (load_data, accuracy, pct, confusion_matrix,
                    species_to_family_map, DecisionTree)

np.set_printoptions(linewidth=220)


class HierarchicalClassifier:
    # First find family, then further find species. This is Hierarchical. 
    def __init__(self, router, experts, family_names):
        self.router = router
        self.experts = experts
        self.family_names = family_names      # family_names[i] = name of family index i

    def predict_family(self, X):
        # PRedicts family.
        return self.router.predict(X)

    def _predict_given_family(self, X, fam_idx):
        # Send each family to their expert, find species. 
        out = np.empty(len(X), dtype=int)
        for f, name in enumerate(self.family_names):
            mask = (fam_idx == f)             # rows routed to family f
            if mask.any():
                out[mask] = self.experts[name].predict(X[mask])
        return out

    def predict(self, X):
        # Family then Species
        return self._predict_given_family(X, self.predict_family(X))

    def predict_oracle(self, X, true_family):
        # Use true family to measure species alone.
        return self._predict_given_family(X, true_family)


def fit_hierarchy(Xtr, ysp_tr, yfam_tr, family_names, criterion):
   # Train both, router and species.
    router = DecisionTree(criterion, max_depth=None, min_samples_split=2).fit(Xtr, yfam_tr)
    experts = {}
    for f, name in enumerate(family_names):
        rows = (yfam_tr == f)                 # TRUE family membership (not the router's guess!)
        # A family with a single species gives a pure node -> the tree is one leaf,
        # i.e. a constant predictor.  The DecisionTree handles this without crashing.
        experts[name] = DecisionTree(criterion, max_depth=None, min_samples_split=2).fit(
            Xtr[rows], ysp_tr[rows])
    return HierarchicalClassifier(router, experts, family_names)


def main():
    D = load_data()
    Xtr, Xte = D["Xtr"], D["Xte"]
    ysp_tr, ysp_te = D["ysp_tr"], D["ysp_te"]
    yfam_tr, yfam_te = D["yfam_tr"], D["yfam_te"]
    fam_names, sp_names = D["family_names"], D["species_names"]
    K, F = len(sp_names), len(fam_names)
    sp2fam = species_to_family_map(ysp_tr, yfam_tr, K)

    print("\nSpecies per family (from training data):")
    for f in range(F):
        print("  %-18s %s" % (fam_names[f], list(sp_names[sp2fam == f])))

    summary = {}
    for crit in ("gini", "entropy"):
        print("\n"+ "\nCRITERION: %s\n" % crit.upper())
        H = fit_hierarchy(Xtr, ysp_tr, yfam_tr, fam_names, crit)

        # predictions 
        fam_tr, fam_te = H.predict_family(Xtr), H.predict_family(Xte)
        sp_tr, sp_te = H.predict(Xtr), H.predict(Xte)
        sp_oracle = H.predict_oracle(Xte, yfam_te)

        # metrics
        A_router_tr, A_router = accuracy(yfam_tr, fam_tr), accuracy(yfam_te, fam_te)
        A_overall_tr, A_overall = accuracy(ysp_tr, sp_tr), accuracy(ysp_te, sp_te)
        A_oracle = accuracy(ysp_te, sp_oracle)

        router_right = (fam_te == yfam_te)
        species_wrong = (sp_te != ysp_te)
        pA = float(np.mean(router_right & species_wrong))    # router right, expert wrong
        pB = 1.0 - A_router                                  # router wrong (species surely wrong)

        print("Router  accuracy  train=%s%%  test=%s%%" % (pct(A_router_tr), pct(A_router)))
        print("Overall accuracy  train=%s%%  test=%s%%" % (pct(A_overall_tr), pct(A_overall)))
        print("Oracle accuracy (test, perfect router) = %s%%" % pct(A_oracle))
        print("Failure modes (test): pA (router right, expert wrong) = %s%%,  pB (router wrong) = %s%%"
              % (pct(pA), pct(pB)))

        # numerical check: A_overall = 1 - pA - pB = A_router - pA
        ok = np.isclose(A_overall, A_router - pA) and np.isclose(A_overall, 1 - pA - pB)
        print("Check Aoverall = Arouter - pA :  %.6f = %.6f - %.6f  -> %s"
              % (A_overall, A_router, pA, "OK" if ok else "MISMATCH"))
        assert ok

        # Also verify the claim "a wrong router => species always wrong".
        assert not np.any((~router_right) & (sp_te == ysp_te)), "species right despite wrong family?!"

        # confusion matrices 
        print("\nRouter confusion matrix (rows = true family, cols = predicted):")
        print("   order:", list(fam_names))
        print(confusion_matrix(yfam_te, fam_te, F))
        print("\nFinal species confusion matrix (rows = true species, cols = predicted):")
        print("   order:", list(sp_names))
        print(confusion_matrix(ysp_te, sp_te, K))

        # per-family test accuracy 
        print("\nPer-family test accuracy (samples whose TRUE family is f):")
        print("  %-18s %6s %12s %14s" % ("family", "n", "router rec.", "species acc."))
        for f in range(F):
            m = (yfam_te == f)
            print("  %-18s %6d %11s%% %13s%%" % (fam_names[f], m.sum(),
                                                 pct(accuracy(yfam_te[m], fam_te[m])),
                                                 pct(accuracy(ysp_te[m], sp_te[m]))))

        # comparison with the flat tree 
        flat = DecisionTree(crit).fit(Xtr, ysp_tr)
        flat_sp = flat.predict(Xte)
        flat_species_acc = accuracy(ysp_te, flat_sp)
        flat_family_acc = accuracy(yfam_te, sp2fam[flat_sp])
        print("\nComparison with the FLAT tree (%s):" % crit)
        print("  species accuracy : hierarchical %s%%  vs flat %s%%" % (pct(A_overall), pct(flat_species_acc)))
        print("  family  accuracy : router       %s%%  vs flat-derived %s%%" % (pct(A_router), pct(flat_family_acc)))
        print("  oracle (experts alone) = %s%%, price of router errors = %s points"
              % (pct(A_oracle), "%.2f" % (100 * (A_oracle - A_overall))))
        summary[crit] = dict(tr=A_overall_tr, te=A_overall, router=A_router, oracle=A_oracle,
                             pA=pA, pB=pB, flat=flat_species_acc)

    print("\nRESULTS MATRIX ROWS: 4. Hierarchical (Family acc. = router test acc.)")
    print("%-10s %9s %9s %14s" % ("Criterion", "Train", "Test", "Router(test)"))
    for crit in ("gini", "entropy"):
        s = summary[crit]
        print("%-10s %9s %9s %14s" % (crit, pct(s["tr"]), pct(s["te"]), pct(s["router"])))

    print("\nTable 3: hierarchical failure analysis (test set, %)")
    print("%-10s %11s %11s %18s %14s" % ("Criterion", "Router acc", "Oracle acc", "(A) rtr right/exp wrong", "(B) rtr wrong"))
    for crit in ("gini", "entropy"):
        s = summary[crit]
        print("%-10s %11s %11s %18s %14s" % (crit, pct(s["router"]), pct(s["oracle"]), pct(s["pA"]), pct(s["pB"])))

if __name__ == "__main__":
    main()
