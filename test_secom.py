import numpy as np

import secom


def test_forward_finds_a_drift_that_shuffling_hides():
    """One sensor flips its meaning halfway: only the time-ordered score may notice."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    x = rng.normal(size=(600, 3))
    x[:, 0] += 3 * y * np.where(np.arange(600) < 300, 1, -1)
    first_after_flip = secom.forward(x, y, np.arange(600), "LR")[2]
    assert first_after_flip["auroc"] < 0.2 and first_after_flip["n_train"] == 300
    assert secom.mean(secom.forward(x, y, rng.permutation(600), "LR")) > 0.4


def test_selecting_on_all_data_inflates_pure_noise():
    rng = np.random.default_rng(1)
    honest, leaky = secom.selection(rng.normal(size=(300, 500)), (np.arange(300) % 5 == 0).astype(int), 0)
    assert abs(honest - 0.5) < 0.12 and leaky > 0.75


def test_top_t_ranks_the_real_signal_first_and_survives_constant_columns():
    rng = np.random.default_rng(2)
    y = np.arange(200) % 2
    x = rng.normal(size=(200, 60))
    x[:, 7] += 5 * y
    x[:, 8] = 1.0
    x[:, 9] = np.nan
    chosen = secom.top_t(x, y)
    assert chosen[0] == 7 and not {8, 9} & set(chosen)


def test_swap_keeps_the_label_sequence():
    y = np.random.default_rng(3).integers(0, 2, 100)
    o = secom.swap_within_class(y, 0)
    assert (y[o] == y).all() and sorted(o) == list(range(100)) and (o != np.arange(100)).any()
