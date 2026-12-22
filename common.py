import sys
import numpy as np
import pandas as pd

# An unconstrained tree can be fairly deep and my builder is recursive, so
# allow deeper recursion than Python's default (1000) just to be safe.
sys.setrecursionlimit(10000)

DATA_FILE = "Frogs_MFCCs.csv"   # must sit in the folder you run the scripts from


# Train/Test split
def stratified_split(labels, test_frac=0.2, seed=42):
    rng = np.random.RandomState(seed)          # fixed seed => identical split for everyone
    test = []
    for c in np.unique(labels):                # loop over each class label
        idx = rng.permutation(np.where(labels == c)[0])   # shuffled row ids of class c
        test.extend(idx[:int(round(test_frac * len(idx)))])  # first 20% -> test
    test = np.sort(np.array(test))
    train = np.setdiff1d(np.arange(len(labels)), test)    # everything else -> train
    return train, test


# Load data
def load_data(path=DATA_FILE, verbose=True):
    # Reads CDSV and only gives the 22 columns we need
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]           # CSV headers can have stray spaces
    feat_cols = [c for c in df.columns if c.startswith("MFCCs")]
    assert len(feat_cols) == 22, "expected 22 MFCC columns, found %d" % len(feat_cols)

    X = df[feat_cols].to_numpy(dtype=float)                # (7195, 22) feature matrix

    # np.unique(..., return_inverse=True) gives (sorted unique names, integer code per row)
    family_names, y_fam = np.unique(df["Family"].astype(str).str.strip().to_numpy(),
                                    return_inverse=True)
    species_names, y_sp = np.unique(df["Species"].astype(str).str.strip().to_numpy(),
                                    return_inverse=True)

    # Split on SPECIES (so it is approximately stratified on Family too).
    train, test = stratified_split(y_sp, test_frac=0.2, seed=42)

    data = dict(
        Xtr=X[train], Xte=X[test],
        ysp_tr=y_sp[train], ysp_te=y_sp[test],       # species labels (0..9)
        yfam_tr=y_fam[train], yfam_te=y_fam[test],   # family labels  (0..3)
        species_names=species_names, family_names=family_names,
    )
    if verbose:
        print("Loaded %d rows, %d features | train=%d, test=%d | %d species, %d families"
              % (len(X), X.shape[1], len(train), len(test),
                 len(species_names), len(family_names)))
    return data



def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def pct(x):
    return "%.2f" % (100.0 * x)


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def majority_vote(pred_matrix, n_classes):
    #Necessary for Ensemble learning methods, vote & majority. np.argmax takes FIRST max if there is a tie
    T, n = pred_matrix.shape
    votes = np.zeros((n, n_classes), dtype=int)
    for t in range(T):                               # loop over trees (not samples)
        votes[np.arange(n), pred_matrix[t]] += 1     # each tree adds one vote per sample
    return np.argmax(votes, axis=1)


def species_to_family_map(y_species, y_family, n_species):
    m = np.zeros(n_species, dtype=int)
    for s in range(n_species):
        fams = np.unique(y_family[y_species == s])
        assert len(fams) == 1, "species %d appears in several families" % s
        m[s] = fams[0]
    return m


# Main Decision Tree
class DecisionTree:
    """
    Gini Impurity = 1 - sum (p_i^2)
    Entropy Impurity = sum(-p_i log2 p_i)

    How the tree is stored
    Node i is described by parallel arrays (a "structure of arrays"):
        feature_[i]   column index tested at node i  (-1 means "leaf")
        threshold_[i] the t in "x_j <= t"
        left_[i], right_[i]  ids of the child nodes
        value_[i]     the class predicted if we stop at node i (weighted majority)
    """

    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2,
                 max_features=None, rng=None):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng

    # impurity
    def _impurity(self, counts, totals):
        p = counts / np.maximum(totals, 1e-300)[:, None]      # guard against /0
        if self.criterion == "gini":
            return 1.0 - np.sum(p * p, axis=1)
        # entropy: define 0*log2(0) := 0 by replacing p=0 with 1 inside the log
        safe = np.where(p > 0, p, 1.0)
        return -np.sum(np.where(p > 0, p * np.log2(safe), 0.0), axis=1)

    # fitting
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n, d = X.shape
        self.n_features_ = d

        # Re-code labels as 0..K-1 (classes_ keeps the original labels, sorted).
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        K = len(self.classes_)

        # Default: all samples equally important, w = 1/N.
        if sample_weight is None:
            w = np.full(n, 1.0 / n)
        else:
            w = np.asarray(sample_weight, dtype=float)

        # Weighted one-hot matrix: row n has weight w_n in the column of its class.
        # Summing rows of this matrix over any group of samples gives the
        # class-weight totals of that group in one shot (this is what makes
        # "cumulative class counts" possible later).
        onehot = np.zeros((n, K))
        onehot[np.arange(n), y_idx] = 1.0
        self._WY = onehot * w[:, None]
        self._X = X
        self._y = y_idx
        self._depth_limit = np.inf if self.max_depth is None else self.max_depth

        # growing lists (converted to numpy arrays when finished)
        self._feat, self._thr, self._left, self._right = [], [], [], []
        self._val, self._gain = [], []

        self._build(np.arange(n), depth=0)          # recursive growth from the root

        self.feature_ = np.array(self._feat, dtype=int)
        self.threshold_ = np.array(self._thr, dtype=float)
        self.left_ = np.array(self._left, dtype=int)
        self.right_ = np.array(self._right, dtype=int)
        self.value_ = np.array(self._val, dtype=int)
        self.gain_ = np.array(self._gain, dtype=float)
        # free the training data references (not needed for prediction)
        del self._X, self._WY, self._y
        return self

    def _new_node(self, majority_class):
        """Append a fresh LEAF node and return its id (we turn it into an internal node later if it splits)."""
        self._feat.append(-1)
        self._thr.append(0.0)
        self._left.append(-1)
        self._right.append(-1)
        self._val.append(majority_class)
        self._gain.append(0.0)
        return len(self._feat) - 1

    def _build(self, idx, depth):
        """
        Grow the subtree for the samples whose row numbers are in `idx`.
        Returns the id of the node created.
        """
        WY = self._WY[idx]                       # weighted one-hot rows of this node
        class_w = WY.sum(axis=0)                 # weight of every class in this node
        total = class_w.sum()                    # total weight in this node
        majority = int(np.argmax(class_w))       # weighted majority (ties -> smallest label)
        node = self._new_node(majority)          # start as a leaf predicting the majority

        # stopping rules: the node stays a leaf 
        yn = self._y[idx]
        if np.all(yn == yn[0]):                  # (1) pure node: only one class present
            return node
        if depth >= self._depth_limit:           # (2) max_depth reached
            return node
        if len(idx) < self.min_samples_split:    # (3) too few samples
            return node

        split = self._best_split(idx, class_w, total)
        if split is None:                        # (4) no split with positive gain
            return node
        gain, j, t = split

        # turn the leaf into an internal node and recurse
        go_left = self._X[idx, j] <= t           # boolean mask: which samples satisfy x_j <= t
        self._feat[node] = j
        self._thr[node] = t
        self._gain[node] = gain
        self._left[node] = self._build(idx[go_left], depth + 1)
        self._right[node] = self._build(idx[~go_left], depth + 1)
        return node

    def _best_split(self, idx, class_w, total):
        
        d = self.n_features_
        if self.max_features is None:
            feats = range(d)                                   # look at all features
        else:
            # Random Forest: fresh random subset of m features at EVERY node.
            m = min(self.max_features, d)
            feats = np.sort(self.rng.choice(d, m, replace=False))   # sorted => ascending index for tie-break

        Xn = self._X[idx]
        WY = self._WY[idx]
        parent_imp = self._impurity(class_w[None, :], np.array([total]))[0]

        best_gain, best_j, best_t = 0.0, -1, 0.0
        EPS = 1e-12                                # numerical tolerance for "positive gain" and ties

        for j in feats:                            # ascending index => earlier feature wins ties
            col = Xn[:, j]
            order = np.argsort(col, kind="stable")
            xs = col[order]                        # sorted feature values

            # A cut between position i and i+1 is only possible if the values differ.
            valid = xs[:-1] < xs[1:]
            pos = np.nonzero(valid)[0]             # positions i of valid cuts
            if len(pos) == 0:
                continue                           # feature is constant in this node

            cum = np.cumsum(WY[order], axis=0)[:-1]   # left class weights for a cut after i
            left_cnt = cum[pos]                    # keep only valid cuts
            left_tot = left_cnt.sum(axis=1)
            right_cnt = class_w[None, :] - left_cnt   # right = node - left
            right_tot = total - left_tot

            # Gain = Imp(parent) - [W_L/W * Imp(L) + W_R/W * Imp(R)]
            gains = (parent_imp
                     - (left_tot / total) * self._impurity(left_cnt, left_tot)
                     - (right_tot / total) * self._impurity(right_cnt, right_tot))

            gmax = gains.max()
            # first (lowest-threshold) cut whose gain equals the max within EPS
            k = np.nonzero(gains >= gmax - EPS)[0][0]
            g = gains[k]

            # strictly better (by more than EPS) than anything seen so far?
            # Using ">" (not ">=") means an equal-gain LATER feature never replaces
            # an earlier one -> lower feature index wins ties.
            if g > best_gain + EPS:
                i = pos[k]
                t = 0.5 * (xs[i] + xs[i + 1])      # midpoint threshold
                if not (t < xs[i + 1]):            # float safety: midpoint must separate the two values
                    t = xs[i]
                best_gain, best_j, best_t = g, j, t

        if best_j < 0:
            return None                            # nothing with positive gain
        return best_gain, best_j, best_t

    # prediction
    def predict(self, X):
        
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        while True:
            f = self.feature_[node]                # feature tested at each sample's node (-1 = leaf)
            active = np.nonzero(f >= 0)[0]         # samples still at an internal node
            if len(active) == 0:
                break
            cur = node[active]
            go_left = X[active, f[active]] <= self.threshold_[cur]
            node[active] = np.where(go_left, self.left_[cur], self.right_[cur])
        return self.classes_[self.value_[node]]    # map class index back to original label

    # inspection
    def n_nodes(self):
        return len(self.feature_)

    def n_leaves(self):
        return int(np.sum(self.feature_ < 0))
