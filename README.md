# Identifying Frog Species From Their Calls

Assignment 1 for BITS F464 (Machine Learning), BITS Pilani.
By Tarun Teja Uppuluri and Abhiram Putta.

The project identifies a frog's species from a recording of its call, using classifiers written from scratch in NumPy (pandas is used only to load the data). It compares two strategies: predicting the species directly ("flat"), and predicting the family first and then the species within it ("hierarchical").

## The data

The [Anuran Calls (MFCCs)](https://archive.ics.uci.edu/ml/datasets/Anuran+Calls+(MFCCs)) dataset from the UCI repository has 7,195 calls from 10 species in 4 families. Each call is described by 22 MFCCs, which are numbers summarising the shape of its sound spectrum. The data is split into 5,756 training and 1,439 test calls, keeping the species proportions the same in both.

## What each part does

1. **Decision tree** (`part1_decision_tree.py`): a single tree with Gini or entropy splits, sanity checks, and a sweep over tree depth.
2. **Bagging and boosting** (`part2_bagging_boosting.py`): 25 bagged trees, and AdaBoost (the multi-class SAMME version) with 50 shallow trees.
3. **Random forest** (`part3_random_forest.py`): 50 trees that consider 4 random features at each split, plus a check of how often the individual trees agree.
4. **Hierarchical classifier** (`part4_hierarchical.py`): a "router" tree picks the family, then an "expert" tree for that family picks the species. The script also traces which stage causes the errors.
5. **Gaussian Naive Bayes** (`part5_naive_bayes.py`): a simple probabilistic baseline, with a look at how correlated the features are.

## Results

Species accuracy on the test set:

| Method | Gini | Entropy |
|---|---|---|
| Single decision tree | 94.93% | 95.41% |
| Bagging | 96.66% | 96.87% |
| AdaBoost (depth 3) | 95.34% | 94.16% |
| **Random forest** | **97.78%** | **97.64%** |
| Hierarchical trees | 93.82% | 94.65% |
| Gaussian Naive Bayes | 90.34% | n/a |

- **The random forest did best.** Its trees agree with each other less often than the bagged trees do (about 90% of the time against 92–93%), so combining them cancels out more of their individual mistakes.
- **Going through the family first didn't help.** If the router picks the wrong family, the species is always wrong too. Given the correct family, the experts reach about 98%, so most of the hierarchical model's errors come from the router.
- **Naive Bayes came last.** It assumes the features are independent within each species, but many MFCCs are strongly correlated, with one pair reaching −0.9.

Calls from the same recording can appear in both the training and test sets, so accuracy on completely new recordings would probably be lower.

## Running it

```
pip install numpy pandas
python part1_decision_tree.py
python part2_bagging_boosting.py
python part3_random_forest.py
python part4_hierarchical.py
python part5_naive_bayes.py
```

Run the scripts from this folder, because they load `Frogs_MFCCs.csv` by relative path. Each one prints its own results, and none should take more than about a minute. The project was developed with Python 3.11.17, NumPy 2.4.6 and pandas 3.1.0.

`common.py` holds the code shared by every part: data loading, the train/test split, metrics and the `DecisionTree` class.
