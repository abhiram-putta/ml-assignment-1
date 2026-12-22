import numpy as np
from common import load_data, accuracy, pct, species_to_family_map

np.set_printoptions(linewidth=250, precision=2, suppress=True)


class GaussianNB:
    # Simple Naive Bayes.
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        K, d = len(self.classes_), X.shape[1]
        N = len(X)

        # epsilon = 1e-9 * (largest per-feature variance of the whole training set).
        # It keeps variances strictly positive (no division by zero).
        self.epsilon_ = self.var_smoothing * np.max(np.var(X, axis=0))

        self.log_prior_ = np.zeros(K)
        self.mu_ = np.zeros((K, d))
        self.var_ = np.zeros((K, d))
        for k, c in enumerate(self.classes_):
            Xc = X[y == c]                                   # rows of class c
            self.log_prior_[k] = np.log(len(Xc) / N)         # log pi_c, pi_c = n_c / N
            self.mu_[k] = Xc.mean(axis=0)                    # mu_cj
            # sigma2_cj = (1/n_c) sum (x - mu)^2  + eps   (np.var uses the 1/n_c form)
            self.var_[k] = Xc.var(axis=0) + self.epsilon_
        return self

    def _log_posterior(self, X):
        #Unnormalised Log Posterior
        X = np.asarray(X, dtype=float)
        diff2 = (X[:, None, :] - self.mu_[None, :, :]) ** 2             # (x_j - mu_cj)^2
        log_lik = -0.5 * np.sum(np.log(2 * np.pi * self.var_)[None, :, :]
                                + diff2 / self.var_[None, :, :], axis=2)  # sum over the d features
        return self.log_prior_[None, :] + log_lik                        # (n, K)

    def predict(self, X):
        return self.classes_[np.argmax(self._log_posterior(X), axis=1)]  # ties -> smallest label


def sanity_check():
    X = np.array([[0.], [2.], [10.], [12.]])
    y = np.array([0, 0, 1, 1])
    nb = GaussianNB().fit(X, y)
    p = nb.predict(np.array([[3.], [9.]]))
    print("Sanity: means=%s variances=%s  predict(3)=%d (want 0), predict(9)=%d (want 1)"
          % (nb.mu_.ravel(), nb.var_.ravel(), p[0], p[1]))
    assert p[0] == 0 and p[1] == 1


def main():
    sanity_check()
    D = load_data()
    Xtr, Xte = D["Xtr"], D["Xte"]
    ytr, yte = D["ysp_tr"], D["ysp_te"]
    K = len(D["species_names"])
    sp2fam = species_to_family_map(ytr, D["yfam_tr"], K)

    nb = GaussianNB(var_smoothing=1e-9).fit(Xtr, ytr)
    p_tr, p_te = nb.predict(Xtr), nb.predict(Xte)
    tr, te = accuracy(ytr, p_tr), accuracy(yte, p_te)
    fam = accuracy(D["yfam_te"], sp2fam[p_te])          # derived family accuracy

    print("\nRESULTS MATRIX ROW: 5. Gaussian Naive Bayes")
    print("%-10s %9s %9s %12s" % ("", "Train", "Test", "Family(test)"))
    print("%-10s %9s %9s %12s" % ("--", pct(tr), pct(te), pct(fam)))

    # how correlated are the features? 
    C = np.corrcoef(Xtr, rowvar=False)                  # (22, 22) correlation of TRAINING features
    off = ~np.eye(C.shape[0], dtype=bool)               # mask that ignores the diagonal (always 1)
    print("\nCorrelation matrix of the 22 training MFCCs (rounded to 2 decimals):")
    print(C)
    print("\nMean |corr| off-diagonal = %.3f, max |corr| = %.3f" % (np.mean(np.abs(C[off])), np.max(np.abs(C[off]))))
    print("Number of feature pairs with |corr| > 0.5: %d of %d"
          % (np.sum(np.triu(np.abs(C) > 0.5, k=1)), 22 * 21 // 2))
    iu = np.triu_indices(22, k=1)                       # each pair once
    top = np.argsort(-np.abs(C[iu]))[:5]
    print("Five most correlated pairs (1-based MFCC index):")
    for t in top:
        print("   MFCC_%d & MFCC_%d : %.3f" % (iu[0][t] + 1, iu[1][t] + 1, C[iu][t]))


if __name__ == "__main__":
    main()
