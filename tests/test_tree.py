import numpy as np

from decision_trees_bias_variance import DecisionTree, find_best_split


def test_find_best_split_separates_simple_binary_feature():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0, 0, 1, 1])

    thresholds, ginis, threshold_best, gini_best = find_best_split(x, y)

    assert thresholds.tolist() == [0.5, 1.5, 2.5]
    assert threshold_best == 1.5
    assert gini_best == max(ginis)


def test_decision_tree_fits_xor_like_categorical_data():
    x = np.array(
        [
            ["low", "left"],
            ["low", "right"],
            ["high", "left"],
            ["high", "right"],
        ],
        dtype=object,
    )
    y = np.array([0, 1, 1, 0])

    tree = DecisionTree(
        feature_types=["categorical", "categorical"],
        max_depth=2,
        min_samples_leaf=1,
        min_samples_split=2,
    )
    tree.fit(x, y)

    assert np.array_equal(tree.predict(x), y)
