from inboxsignal.train.grid import GRID, choose, run_name


def r(name, f1, loss, epochs):
    return {"best_val_macro_f1": f1, "best_val_loss": loss,
            "config": {"run_name": name, "epochs": epochs}}  # fmt: skip


def test_choice_rule():
    runs = [r("a", 0.95, 0.20, 4), r("b", 1.0, 0.30, 6), r("c", 1.0, 0.10, 6), r("d", 1.0, 0.10, 4)]
    assert choose(runs)["config"]["run_name"] == "d"


def test_grid_is_small_and_unique():
    assert len(GRID) <= 8 and len({run_name(*g) for g in GRID}) == len(GRID)
