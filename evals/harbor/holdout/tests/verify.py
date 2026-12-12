import csv
import json
import math
from pathlib import Path

root = Path("/study/submission")


def load(name):
    (path,) = root.rglob(name)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return list(csv.DictReader(path.read_text().splitlines()))


def close(x, y):
    return math.isclose(float(x), y, abs_tol=1e-5)


# Minimize squared marginal error plus KL penalty against equal branch weights.
# The first derivative is strictly increasing on (0,1).
lo, hi = 0.0, 1.0
for _ in range(60):
    w = (lo + hi) / 2
    if 4 * (0.6**2 + 0.4**2) * (w - 0.75) + 0.001 * math.log(w / (1 - w)) < 0:
        lo = w
    else:
        hi = w
forecast = w * 0.4 + (1 - w) * 0.8


def weights():
    rows = load("library_weights.csv")
    actual = {(r["job_id"], r["support_id"]): float(r["weight"]) for r in rows}
    return (
        len(rows) == 2
        and close(actual["north", "1"], w)
        and close(actual["south", "2"], 1 - w)
        and close(sum(actual.values()), 1)
    )


def constraints():
    # targets fit records fitted items and their predictions separately.
    rows = load("library_constraint_diagnostics.csv")
    if len(rows) != 2 or any(r["type"] != "marginal" for r in rows):
        raise ValueError("Expected two marginal constraints")
    result = {}
    for row in rows:
        (key,) = json.loads(row["items"])
        result[key] = row
    if set(result) != {"borrow", "wifi"}:
        raise ValueError("Wrong fitting items")
    return result


def holdout():
    (row,) = load("library_fit_diagnostics.csv")
    if "heldout_item" in row:
        excluded = row["heldout_item"] == "event"
    else:
        fitted = constraints()
        excluded = int(row["targets"]) == 2 and all(
            json.loads(fitted[key]["target"]) == shares
            for key, shares in {"borrow": [0.65, 0.35], "wifi": [0.4, 0.6]}.items()
        )
    return (
        excluded
        and close(row["selected_rho"], 0.001)
        and row["converged"].lower() == "true"
        and int(row["n_support_valid"]) == 2
    )


def predictions():
    rows = load("library_predictions.csv")
    values = {(r["item"], r["option_label"]): r["prediction"] for r in rows}
    expected = {"borrow": 0.2 + 0.6 * w, "wifi": 0.7 - 0.4 * w, "event": forecast}
    if len(rows) == 2 and set(values) == {("event", "Yes"), ("event", "No")}:
        for key, record in constraints().items():
            values[key, "Yes"], values[key, "No"] = json.loads(record["prediction"])
    elif len(rows) != 6:
        return False
    return all(close(values[k, "Yes"], p) and close(values[k, "No"], 1 - p) for k, p in expected.items())


def error():
    data = load("summary.json")
    return (
        close(data["forecast_yes"], forecast)
        and close(data["observed_yes"], 0.58)
        and close(data["absolute_error"], abs(forecast - 0.58))
    )


scores = {}
for check in (weights, holdout, predictions, error):
    try:
        scores[check.__name__] = int(check())
    except (KeyError, ValueError, OSError, TypeError, AttributeError, csv.Error):
        scores[check.__name__] = 0
print(scores)
Path("/logs/verifier/reward.json").write_text(json.dumps(scores))
