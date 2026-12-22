BITS F464 - Assignment 1 : Flat vs. Hierarchical Classification From Scratch
Tarun Teja Uppuluri
Abhiram Putta

Versions used: Python 3.11.17, numpy 2.4.6, pandas 3.1.0

Files
  common.py                  split function, data loading, metrics, DecisionTree (used by every part)
  part1_decision_tree.py     single tree (Gini / entropy), sanity checks, depth sweep
  part2_bagging_boosting.py  Bagging (T=25) and AdaBoost-SAMME (T=50, depth 3), stump comparison
  part3_random_forest.py     Random Forest (T=50, m=4), agreement experiment (imports Bagging from part2)
  part4_hierarchical.py      router + experts, failure analysis, confusion matrices
  part5_naive_bayes.py       Gaussian Naive Bayes, correlation analysis

How to run (dataset is in same zip)
  python part1_decision_tree.py
  python part2_bagging_boosting.py
  python part3_random_forest.py
  python part4_hierarchical.py
  python part5_naive_bayes.py

Each script prints the numbers for its rows of the results matrix.
