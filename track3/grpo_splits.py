"""Task pack splits for Track 3 (importable without torch)."""
ENV = "http://127.0.0.1:8200"
TASKS = {"click-button": 7, "click-icon": 6, "color-picker": 5, "right-click-menu": 5,
         "spreadsheet-cell": 5, "toggle-switch": 5, "typing-input": 5}
HELDOUT_TASK = "toggle-switch"  # never trained on: task-level transfer


def splits():
    train, held_var, held_task = [], [], []
    for t, n in TASKS.items():
        for v in range(n):
            if t == HELDOUT_TASK:
                held_task.append((t, v))
            elif v >= n - 2:  # last two variants of every training task are held out
                held_var.append((t, v))
            else:
                train.append((t, v))
    return {"train": train, "heldout_variants": held_var, "heldout_task": held_task}


