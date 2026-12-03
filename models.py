"""Models, experiments, and plots for ET classification, called from 04_ML.ipynb.

The three models follow the CS441 homework code:
- Logistic regression and the C search come from HW2 (Part 2c).
- The random forest comes from HW4 (Part 1). It is tuned by min_samples_leaf.
- The PyTorch MLP, its data loaders, training loop, and evaluation come from
  HW4 (Part 2). It adds dropout, weight decay, and early stopping on macro F1.
- The precision-recall curves come from HW3 (Part 1.3).

Feature files come from 03_extract_features.py. Each sample has two forms:
- "raw": every variable at the nine history times (-48 h to 0 h every 6 h).
- "change": every variable at the prediction time plus its 24-hour and 48-hour
  changes (heading has the prediction-time value only).
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, f1_score,
    matthews_corrcoef, precision_recall_curve, precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parent
FEATURE_DIR = PROJECT / "data/processed/features"
RESULTS_DIR = PROJECT / "data/processed/ml_results"
SPLITS = ("train", "train_all", "val", "test")
META_COLUMNS = ("sample_id", "history_time", "label")
HISTORY_STEPS = 9  # -48 h through 0 h
STEP_HOURS = 6
OFFSETS = STEP_HOURS * (np.arange(HISTORY_STEPS) - (HISTORY_STEPS - 1))
NUM_CLASSES = 3
CLASS_NAMES = ("0: no ET in 48 h", "1: ET in 0-24 h", "2: ET in 24-48 h")
SEED = 0
MODEL_NAMES = ("Logistic Regression", "Random Forest", "MLP")

# Variables removed together in the feature exclusion test, with their feature columns.
VARIABLES = {
    "latitude": ("latitude",),
    "heading": ("heading_sin", "heading_cos"),
    "translation_speed": ("translation_speed",),
    "central_pressure": ("central_pressure",),
    "vertical_shear": ("vertical_shear",),
    "sst": ("sst",),
    "cps_b": ("cps_b",),
    "cps_minus_vtu": ("cps_minus_vtu",),
}
CHANGE_SUFFIXES = ("now", "d24h", "d48h")

# Hyperparameters searched on the validation set.
PARAM_GRIDS = {
    "Logistic Regression": [{"C": C} for C in (0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000)],
    "Random Forest": [{"min_samples_leaf": m} for m in (1, 2, 5, 10, 20, 50)],
    "MLP": [{"lr": lr, "weight_decay": wd} for lr in (3e-4, 1e-3) for wd in (1e-4, 1e-3, 1e-2)],
}
MLP_DEFAULTS = {"hidden_size": 64, "dropout": 0.2, "max_epochs": 200, "patience": 30,
                "batch_size": 256}

# "train" is the class-balanced subsample. "train_all" keeps every training candidate.
TRAINING_CONFIGS = {
    "balanced subsample":
        {"train": "train", "class_weight": None, "prior_correction": False},
    "balanced subsample + prior correction":
        {"train": "train", "class_weight": None, "prior_correction": True},
    "all training data, class weighted":
        {"train": "train_all", "class_weight": "balanced", "prior_correction": False},
    "all training data, class weighted + prior correction":
        {"train": "train_all", "class_weight": "balanced", "prior_correction": True},
}

# Sets device to "cuda" if a GPU is available (from HW4)
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(split, feature_dir=FEATURE_DIR):
    """Load one split. Return (x, y) where x is a DataFrame indexed by sample_id.

    x holds the raw history columns "<variable>_t<offset>h" and the change
    columns "<variable>_now", "<variable>_d24h", and "<variable>_d48h".
    """
    feature_dir = Path(feature_dir)
    history = pd.read_csv(feature_dir / f"{split}_features.csv", dtype={"sample_id": str})
    summary = pd.read_csv(feature_dir / f"{split}_summary.csv", dtype={"sample_id": str})
    variables = [c for c in history.columns if c not in META_COLUMNS]
    if len(history) % HISTORY_STEPS:
        raise ValueError(f"{split}: {len(history)} rows is not a multiple of {HISTORY_STEPS}.")
    n = len(history) // HISTORY_STEPS

    # Rows are written sample by sample, earliest history time first.
    labels = history["label"].to_numpy().reshape(n, HISTORY_STEPS)
    ids = history["sample_id"].to_numpy().reshape(n, HISTORY_STEPS)
    times = pd.to_datetime(history["history_time"]).to_numpy().reshape(n, HISTORY_STEPS)
    if not ((labels == labels[:, :1]).all() and (ids == ids[:, :1]).all()):
        raise ValueError(f"{split}: rows of one sample do not share an ID and label.")
    if not (np.diff(times, axis=1) == np.timedelta64(STEP_HOURS, "h")).all():
        raise ValueError(f"{split}: history times are not consecutive {STEP_HOURS}-hour steps.")
    if not (np.array_equal(summary["sample_id"].to_numpy(), ids[:, 0])
            and np.array_equal(summary["label"].to_numpy(), labels[:, 0])):
        raise ValueError(f"{split}: the summary file does not match the history file.")

    raw = history[variables].to_numpy(dtype=float).reshape(n, HISTORY_STEPS * len(variables))
    index = pd.Index(ids[:, 0], name="sample_id")
    x = pd.DataFrame(raw, index=index,
                     columns=[f"{v}_t{o}h" for o in OFFSETS for v in variables])
    changes = summary.drop(columns=["sample_id", "label"]).set_axis(index, axis=0)
    return pd.concat([x, changes], axis=1), labels[:, 0].astype(int)


def load_all_splits(feature_dir=FEATURE_DIR):
    """Return {split: (x, y)} for SPLITS."""
    return {split: load_split(split, feature_dir) for split in SPLITS}


def class_counts(data):
    """Tabulate the number of samples in each class for each split."""
    counts = {split: np.bincount(y, minlength=NUM_CLASSES) for split, (_, y) in data.items()}
    table = pd.DataFrame(counts, index=CLASS_NAMES).T
    table["total"] = table.sum(axis=1)
    return table


def class_prior(y, num_classes=NUM_CLASSES):
    """Fraction of samples in each class."""
    return np.bincount(y, minlength=num_classes) / len(y)


def feature_columns(columns, version, variables=None):
    """List the columns for a feature version and a set of variables.

    version is "raw" (nine history values), "change" (current value and
    24/48-hour changes), or "all" (both). variables are keys of VARIABLES.
    """
    variables = list(VARIABLES) if variables is None else list(variables)
    selected = []
    for group in variables:
        for base in VARIABLES[group]:
            if version in ("raw", "all"):
                selected += [f"{base}_t{o}h" for o in OFFSETS]
            if version in ("change", "all"):
                selected += [f"{base}_{suffix}" for suffix in CHANGE_SUFFIXES]
    # Heading has no change columns.
    selected = [c for c in selected if c in set(columns)]
    if not selected:
        raise ValueError(f"No {version} columns found for {variables}.")
    return selected


def make_preprocessor():
    """Fill missing values with the training median, then standardize.

    SST is missing when no ocean cell lies within 500 km, and pressure can be
    missing in IBTrACS. Fit this on the training split only.
    """
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def multiclass_brier(y, proba):
    """Mean over samples of the squared distance between probabilities and the one-hot label."""
    onehot = np.eye(proba.shape[1])[y]
    return np.mean(np.sum((proba - onehot) ** 2, axis=1))


def higher_is_better(metric):
    return metric != "brier"


def evaluate_predictions(y, proba, pred=None):
    """Return accuracy, MCC, macro and per-class precision/recall/F1, and Brier score."""
    pred = np.argmax(proba, axis=1) if pred is None else pred
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=range(NUM_CLASSES), zero_division=0
    )
    scores = {
        "accuracy": accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "macro_precision": p.mean(),
        "macro_recall": r.mean(),
        "macro_f1": f.mean(),
        "brier": multiclass_brier(y, proba),
    }
    for k in range(NUM_CLASSES):
        scores[f"precision_{k}"] = p[k]
        scores[f"recall_{k}"] = r[k]
        scores[f"f1_{k}"] = f[k]
    return scores


def evaluate_model(model, x, y):
    """Score any model with predict_proba and predict."""
    return evaluate_predictions(y, model.predict_proba(x), model.predict(x))


# ---------------------------------------------------------------------------
# Class weights and prior correction
# ---------------------------------------------------------------------------

def balanced_class_weights(y):
    """Weight each class by n / (classes * class count), as in sklearn's "balanced"."""
    classes, counts = np.unique(y, return_counts=True)
    return dict(zip(classes, len(y) / (len(classes) * counts)))


def effective_prior(y, class_weight=None):
    """Class mix the model sees in training. Balanced weights make it uniform."""
    classes, counts = np.unique(y, return_counts=True)
    prior = np.zeros(int(y.max()) + 1)
    prior[classes] = 1 / len(classes) if class_weight == "balanced" else counts / len(y)
    return prior


class PriorCorrected:
    """Rescale probabilities from the training class mix to a target class mix.

    p_adjusted(k) is proportional to p(k) * target(k) / training(k). The target
    is the validation class mix, which matches the operational setting better
    than a balanced training set.
    """

    def __init__(self, model, target_prior):
        self.model = model
        self.target_prior = np.asarray(target_prior)

    def predict_proba(self, x):
        proba = self.model.predict_proba(x) * self.target_prior / self.model.training_prior_
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)


# ---------------------------------------------------------------------------
# Models 1 and 2: Logistic regression (HW2) and random forest (HW4)
# ---------------------------------------------------------------------------

class SklearnModel:
    """Logistic regression or random forest with imputation (and scaling for LR)."""

    def __init__(self, kind, params, class_weight=None):
        self.kind, self.params, self.class_weight = kind, params, class_weight

    def _pipeline(self):
        if self.kind == "Logistic Regression":
            return make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(C=self.params["C"], max_iter=2000,
                                   class_weight=self.class_weight, random_state=SEED),
            )
        if self.kind == "Random Forest":
            # Trees do not need scaling. max_features=1/3 follows HW4.
            return make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestClassifier(
                    n_estimators=self.params.get("n_estimators", 300),
                    min_samples_leaf=self.params["min_samples_leaf"],
                    max_depth=self.params.get("max_depth"), max_features=1 / 3,
                    class_weight=self.class_weight, n_jobs=-1, random_state=SEED,
                ),
            )
        raise ValueError(f"Unknown model {self.kind}")

    def fit(self, x, y, x_val=None, y_val=None):
        self.pipeline = self._pipeline().fit(x, y)
        self.training_prior_ = effective_prior(y, self.class_weight)
        return self

    def predict_proba(self, x):
        return self.pipeline.predict_proba(x)

    def predict(self, x):
        return self.pipeline.classes_[np.argmax(self.predict_proba(x), axis=1)]


# ---------------------------------------------------------------------------
# Model 3: MLP in PyTorch (HW4 Part 2)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """One hidden layer with ReLU (HW4), plus dropout. Outputs unnormalized logits."""

    def __init__(self, input_size, hidden_size, output_size=NUM_CLASSES, dropout=0.0):
        super(MLP, self).__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.layers(x)


def to_loader(x, y, shuffle, num_classes=NUM_CLASSES, batch_size=256):
    """Wrap features and one-hot labels in a DataLoader (HW4)."""
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.nn.functional.one_hot(torch.tensor(y, dtype=torch.long), num_classes).float()
    return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=shuffle)


def display_error_curves(training_losses, validation_losses, title="Training and Validation Loss"):
    """Plot the training and validation loss curves (HW4)."""
    num_epochs = len(training_losses)
    plt.plot(range(1, num_epochs + 1), training_losses, label="Training Loss")
    plt.plot(range(1, num_epochs + 1), validation_losses, label="Validation Loss")
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(loc="best")
    plt.show()


def evaluate_MLP(mlp, loader):
    """Compute mean cross-entropy loss and error rate for a data loader (HW4)."""
    N = 0
    acc = 0
    loss = 0
    loss_function = torch.nn.CrossEntropyLoss()
    mlp.eval()
    with torch.set_grad_enabled(False):
        for inputs, targets in loader:
            N += len(targets)
            outputs = mlp(inputs.to(device))
            y_pred = np.argmax(outputs.cpu().numpy(), axis=1)
            y_gt = np.argmax(targets.numpy(), axis=1)
            acc += np.sum(y_pred == y_gt)
            loss += loss_function(outputs, targets.to(device)).item() * len(targets)
    return loss / N, 1 - acc / N


class TorchMLP:
    """Train the HW4 MLP with AdamW and keep the epoch with the best validation macro F1.

    params needs "lr" and "weight_decay" and may override MLP_DEFAULTS. Set
    "epochs" to train a fixed number of epochs without early stopping.
    """

    def __init__(self, params, class_weight=None):
        self.params = {**MLP_DEFAULTS, **params}
        self.class_weight = class_weight

    def _proba_scaled(self, xs):
        self.mlp.eval()
        with torch.no_grad():
            logits = self.mlp(torch.tensor(xs, dtype=torch.float32).to(device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def fit(self, x, y, x_val=None, y_val=None):
        p = self.params
        self.preprocessor = make_preprocessor().fit(x)
        xs = self.preprocessor.transform(x)
        num_classes = int(y.max()) + 1
        weight = None
        if self.class_weight == "balanced":
            w = balanced_class_weights(y)
            weight = torch.tensor([w[k] for k in range(num_classes)], dtype=torch.float32).to(device)

        torch.manual_seed(SEED)
        self.mlp = MLP(xs.shape[1], p["hidden_size"], num_classes, p["dropout"]).to(device)
        loss_function = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(self.mlp.parameters(), lr=p["lr"],
                                      weight_decay=p["weight_decay"])
        train_loader = to_loader(xs, y, True, num_classes, p["batch_size"])
        early_stopping = y_val is not None and "epochs" not in p
        if y_val is not None:
            xs_val = self.preprocessor.transform(x_val)
            val_loader = to_loader(xs_val, y_val, False, num_classes, p["batch_size"])

        history, best_score, best_epoch, best_state = [], -np.inf, 0, None
        for epoch in range(1, p.get("epochs", p["max_epochs"]) + 1):
            current_loss, count = 0.0, 0
            self.mlp.train()
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                loss = loss_function(self.mlp(inputs), targets)
                loss.backward()
                optimizer.step()
                current_loss += loss.item() * len(inputs)
                count += len(inputs)
            row = {"epoch": epoch, "train_loss": current_loss / count}
            if y_val is not None:
                row["val_loss"] = evaluate_MLP(self.mlp, val_loader)[0]
                pred = np.argmax(self._proba_scaled(xs_val), axis=1)
                row["val_macro_f1"] = f1_score(y_val, pred, average="macro", zero_division=0)
                if early_stopping and row["val_macro_f1"] > best_score:
                    best_score, best_epoch = row["val_macro_f1"], epoch
                    best_state = deepcopy(self.mlp.state_dict())
            history.append(row)
            if early_stopping and epoch - best_epoch >= p["patience"]:
                break

        if early_stopping:
            self.mlp.load_state_dict(best_state)
        self.best_epoch_ = best_epoch if early_stopping else len(history)
        self.history_ = pd.DataFrame(history)
        self.training_prior_ = effective_prior(y, self.class_weight)
        return self

    def predict_proba(self, x):
        return self._proba_scaled(self.preprocessor.transform(x))

    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)


# ---------------------------------------------------------------------------
# Data structures: multi-class and two-step
# ---------------------------------------------------------------------------

def make_estimator(kind, params, class_weight=None):
    if kind == "MLP":
        return TorchMLP(params, class_weight)
    return SklearnModel(kind, params, class_weight)


class TwoStepModel:
    """Step 1 predicts ET within 48 h (classes 1 and 2) versus no ET (class 0).
    Step 2, trained on ET samples only, predicts 0-24 h (class 1) versus 24-48 h (class 2).

    Probabilities combine as P(0) = 1 - P(ET), P(1) = P(ET) * P(0-24 h | ET),
    P(2) = P(ET) * P(24-48 h | ET). Predictions follow the steps: no ET unless
    P(ET) >= 0.5, then the more likely ET timing.
    """

    def __init__(self, make):
        self.make = make

    def fit(self, x, y, x_val=None, y_val=None):
        et_val = None if y_val is None else (y_val > 0).astype(int)
        self.step1 = self.make().fit(x, (y > 0).astype(int), x_val, et_val)
        late = y > 0
        if y_val is None:
            self.step2 = self.make().fit(x[late], (y[late] == 2).astype(int))
        else:
            late_val = y_val > 0
            self.step2 = self.make().fit(x[late], (y[late] == 2).astype(int),
                                         x_val[late_val], (y_val[late_val] == 2).astype(int))
        q, r = self.step1.training_prior_, self.step2.training_prior_
        self.training_prior_ = np.array([q[0], q[1] * r[0], q[1] * r[1]])
        return self

    def _parts(self, x):
        return self.step1.predict_proba(x)[:, 1], self.step2.predict_proba(x)[:, 1]

    def predict_proba(self, x):
        p_et, p_late = self._parts(x)
        return np.column_stack((1 - p_et, p_et * (1 - p_late), p_et * p_late))

    def predict(self, x):
        p_et, p_late = self._parts(x)
        return np.where(p_et >= 0.5, np.where(p_late >= 0.5, 2, 1), 0)


def fit_model(kind, params, x_train, y_train, x_val, y_val, config, structure="multiclass"):
    """Fit one model for a training configuration and data structure."""
    make = lambda: make_estimator(kind, params, config["class_weight"])
    model = TwoStepModel(make) if structure == "two-step" else make()
    model.fit(x_train, y_train, x_val, y_val)
    if config["prior_correction"]:
        model = PriorCorrected(model, class_prior(y_val))
    return model


def tune(kind, x_train, y_train, x_val, y_val, config, structure="multiclass", metric="macro_f1"):
    """Search PARAM_GRIDS[kind] on the validation set (HW2 2c / HW4 Part 1).

    Return (best_params, best_model, table of validation scores).
    """
    sign = 1 if higher_is_better(metric) else -1
    rows, best = [], None
    for params in PARAM_GRIDS[kind]:
        model = fit_model(kind, params, x_train, y_train, x_val, y_val, config, structure)
        score = evaluate_model(model, x_val, y_val)[metric]
        rows.append({**params, f"val_{metric}": score})
        if best is None or sign * score > sign * best[0]:
            best = (score, params, model)
    return best[1], best[2], pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def split_arrays(data, split, columns):
    x, y = data[split]
    return x[columns].to_numpy(dtype=float), y


def storm_ids(x):
    """Storm ID of each sample. sample_id is "<SID>_<YYYYMMDDHH>"."""
    return np.asarray(pd.Index(x.index).str.rsplit("_", n=1).str[0])


def training_config(all_training_data=True, class_weights=True, prior_correction=False):
    """Build a training configuration from True/False options."""
    return {"train": "train_all" if all_training_data else "train",
            "class_weight": "balanced" if class_weights else None,
            "prior_correction": prior_correction}


def evaluate_fitted(fitted, data, columns, label, splits=("val", "test")):
    """Score already-fitted models. Return one row per model and split."""
    rows = []
    for kind, model in fitted.items():
        for split in splits:
            x, y = split_arrays(data, split, columns)
            rows.append({"experiment": label, "model": kind, "split": split,
                         **evaluate_model(model, x, y)})
    return pd.DataFrame(rows)


def run_experiment(data, columns, config, label, structure="multiclass", params=None,
                   kinds=MODEL_NAMES, metric="macro_f1", verbose=True):
    """Train each model (tuning it unless params gives its hyperparameters),
    then score it on validation and test.

    Return (results, fitted models, hyperparameters used).
    """
    x_train, y_train = split_arrays(data, config["train"], columns)
    x_val, y_val = split_arrays(data, "val", columns)
    fitted, used = {}, {}
    for kind in kinds:
        if params is not None and kind in params:
            used[kind] = params[kind]
            fitted[kind] = fit_model(kind, used[kind], x_train, y_train, x_val, y_val,
                                     config, structure)
        else:
            used[kind], fitted[kind], _ = tune(kind, x_train, y_train, x_val, y_val,
                                               config, structure, metric)
        if verbose:
            score = evaluate_model(fitted[kind], x_val, y_val)[metric]
            print(f"{label} | {kind}: {used[kind]}, val {metric} = {score:.3f}", flush=True)
    return evaluate_fitted(fitted, data, columns, label), fitted, used


def with_prior_correction(fitted, target_prior):
    """Wrap fitted models so their probabilities match the target class mix."""
    return {kind: PriorCorrected(model, target_prior) for kind, model in fitted.items()}


def score_table(results, metric="macro_f1", split="val"):
    """Experiments by models for one metric and split, plus the mean over models."""
    rows = results[results["split"] == split]
    table = rows.pivot(index="experiment", columns="model", values=metric)
    table = table.reindex(index=pd.unique(rows["experiment"]),
                          columns=[m for m in MODEL_NAMES if m in table.columns])
    table["mean"] = table.mean(axis=1)
    return table


def best_experiment(results, metric="macro_f1", split="val"):
    """Experiment with the best mean score over models."""
    mean = score_table(results, metric, split)["mean"]
    return mean.idxmax() if higher_is_better(metric) else mean.idxmin()


# ---------------------------------------------------------------------------
# Storm-level bootstrap
# ---------------------------------------------------------------------------

def predictions(fitted, x):
    """Probabilities and class predictions of each fitted model."""
    return {kind: (model.predict_proba(x), model.predict(x)) for kind, model in fitted.items()}


def fast_score(y, proba, pred, metric):
    """Metric from a confusion matrix, fast enough to repeat in a bootstrap."""
    if metric == "brier":
        return multiclass_brier(y, proba)
    k = NUM_CLASSES
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    true, predicted, total = cm.sum(axis=1), cm.sum(axis=0), cm.sum()
    if metric == "macro_f1":
        denominator = true + predicted
        f1 = np.divide(2 * np.diag(cm), denominator, out=np.zeros(k), where=denominator > 0)
        return f1.mean()
    if metric == "mcc":
        numerator = np.trace(cm) * total - true @ predicted
        denominator = np.sqrt((total ** 2 - predicted @ predicted) * (total ** 2 - true @ true))
        return numerator / denominator if denominator > 0 else 0.0
    if metric == "accuracy":
        return np.trace(cm) / total
    return evaluate_predictions(y, proba, pred)[metric]


def bootstrap_indices(groups, n_boot=1000, seed=SEED):
    """Yield sample indices for each bootstrap draw, resampling whole storms.

    Samples from one storm are strongly correlated, so storms, not samples,
    are the independent units. The same seed gives the same draws every time,
    so comparisons are paired.
    """
    storms, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([members[i] for i in rng.integers(len(storms), size=len(storms))])


def paired_bootstrap(preds_a, preds_b, y, groups, metric="macro_f1", n_boot=1000):
    """Bootstrap the skill of A minus B, averaged over models (positive = A better)."""
    sign = 1 if higher_is_better(metric) else -1
    kinds = [k for k in preds_a if k in preds_b]
    diffs = []
    for idx in bootstrap_indices(groups, n_boot):
        a = np.mean([fast_score(y[idx], preds_a[k][0][idx], preds_a[k][1][idx], metric) for k in kinds])
        b = np.mean([fast_score(y[idx], preds_b[k][0][idx], preds_b[k][1][idx], metric) for k in kinds])
        diffs.append(sign * (a - b))
    return np.asarray(diffs)


def summarize_bootstrap(diffs, level=0.9):
    """Mean difference, central confidence interval, and probability that A is better."""
    tail = (1 - level) / 2
    return {"mean": diffs.mean(), "ci_low": np.quantile(diffs, tail),
            "ci_high": np.quantile(diffs, 1 - tail), "p_better": np.mean(diffs > 0)}


def bootstrap_comparison(preds_by_experiment, y, groups, reference, metric="macro_f1",
                         n_boot=1000, level=0.9):
    """Compare every experiment with a reference experiment on the same samples.

    Return a table with the mean skill gain over the reference (averaged over
    models), its confidence interval, and the probability of a gain.
    """
    rows = {}
    for name, preds in preds_by_experiment.items():
        if name != reference:
            diffs = paired_bootstrap(preds, preds_by_experiment[reference], y, groups, metric, n_boot)
            rows[name] = summarize_bootstrap(diffs, level)
    table = pd.DataFrame(rows).T
    table.index.name = f"vs {reference}"
    return table


def bootstrap_metric_table(fitted, x, y, groups, metrics=("macro_f1", "mcc", "brier"),
                           n_boot=1000, level=0.9):
    """Each model's metrics with storm-level bootstrap confidence intervals."""
    preds = predictions(fitted, x)
    draws = {(kind, metric): [] for kind in fitted for metric in metrics}
    for idx in bootstrap_indices(groups, n_boot):
        for kind, (proba, pred) in preds.items():
            for metric in metrics:
                draws[(kind, metric)].append(fast_score(y[idx], proba[idx], pred[idx], metric))
    tail = (1 - level) / 2
    rows = []
    for (kind, metric), values in draws.items():
        proba, pred = preds[kind]
        rows.append({"model": kind, "metric": metric, "value": fast_score(y, proba, pred, metric),
                     "ci_low": np.quantile(values, tail), "ci_high": np.quantile(values, 1 - tail)})
    table = pd.DataFrame(rows).set_index(["model", "metric"]).unstack("metric").swaplevel(axis=1)
    order = pd.MultiIndex.from_product([metrics, ["value", "ci_low", "ci_high"]])
    return table.reindex(index=[k for k in MODEL_NAMES if k in fitted], columns=order)


# ---------------------------------------------------------------------------
# Feature exclusion
# ---------------------------------------------------------------------------

def feature_exclusion_test(data, version, config, structure="multiclass", metric="macro_f1",
                           retune=True, n_boot=1000, level=0.9, variables=None):
    """Train with all variables, then retrain once without each variable.

    With retune=True every case gets its own hyperparameter search. Otherwise
    the all-variable hyperparameters are reused. A storm-level paired
    bootstrap on the validation set gives the probability that each variable
    helps (skill with it minus skill without it, averaged over models).

    Return (results, importance, all-variable hyperparameters).
    """
    variables = list(VARIABLES) if variables is None else list(variables)
    columns = data[config["train"]][0].columns
    x_val_frame, y_val = data["val"]
    groups = storm_ids(x_val_frame)

    all_columns = feature_columns(columns, version, variables)
    results, fitted, params = run_experiment(
        data, all_columns, config, "all features", structure=structure, metric=metric)
    base = predictions(fitted, split_arrays(data, "val", all_columns)[0])
    frames, rows = [results], {}
    for variable in variables:
        kept = feature_columns(columns, version, [v for v in variables if v != variable])
        result, fitted, _ = run_experiment(
            data, kept, config, f"without {variable}", structure=structure,
            params=None if retune else params, metric=metric)
        frames.append(result)
        without = predictions(fitted, split_arrays(data, "val", kept)[0])
        rows[variable] = summarize_bootstrap(
            paired_bootstrap(base, without, y_val, groups, metric, n_boot), level)
    results = pd.concat(frames, ignore_index=True)

    importance = exclusion_importance(results, variables, metric)
    boot = pd.DataFrame(rows).T
    boot.columns = pd.MultiIndex.from_product([["bootstrap"], boot.columns])
    importance = importance.join(boot).sort_values(
        [("bootstrap", "p_better"), ("val", "mean")], ascending=False)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    return results, importance, params


def exclusion_importance(results, variables, metric="macro_f1"):
    """Skill lost when each variable is removed, for validation and test."""
    sign = 1 if higher_is_better(metric) else -1
    drops = {}
    for split in ("val", "test"):
        table = score_table(results, metric, split)
        drop = sign * (table.loc["all features"] - table.loc[[f"without {v}" for v in variables]])
        drops[split] = drop.set_axis(variables, axis=0)
    importance = pd.concat(drops, axis=1)
    importance.index.name = "variable"
    return importance


def important_variables(importance, min_probability=0.8):
    """Variables that help with at least min_probability in the storm bootstrap."""
    return list(importance.index[importance[("bootstrap", "p_better")] >= min_probability])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_exclusion(importance, title, metric="macro_f1"):
    """Validation skill lost when each variable is removed, with bootstrap intervals.

    Bars and whiskers are the validation bootstrap mean and interval. Dots are
    the test-set change, which is not used to choose.
    """
    order = importance.index[::-1]
    boot = importance["bootstrap"].loc[order]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(order) + 1.5))
    ax.barh(y, boot["mean"], xerr=[boot["mean"] - boot["ci_low"], boot["ci_high"] - boot["mean"]],
            color="tab:blue", alpha=0.8, capsize=3, label="val (bootstrap interval)")
    ax.plot(importance[("test", "mean")].loc[order], y, "o", color="tab:orange", label="test")
    for yi, p in zip(y, boot["p_better"]):
        ax.annotate(f"P={p:.2f}", (1.0, yi), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_yticks(y, order)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"Mean {metric} lost when removed (positive = helps)")
    ax.set_title(title)
    ax.grid(True, axis="x")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


def forest_importance(model, columns):
    """Random forest impurity importance per column (one column per step for two-step)."""
    while isinstance(model, PriorCorrected):
        model = model.model
    parts = ({"step 1: ET in 48 h": model.step1, "step 2: 24-48 h vs 0-24 h": model.step2}
             if isinstance(model, TwoStepModel) else {"multi-class": model})
    return pd.DataFrame({name: part.pipeline[-1].feature_importances_
                         for name, part in parts.items()}, index=pd.Index(columns, name="feature"))


def plot_metric_comparison(results, split="test",
                           metrics=("macro_f1", "mcc", "macro_precision", "macro_recall", "brier")):
    """Grouped bar chart of summary metrics for one split. Lower Brier is better."""
    scores = results[results["split"] == split].set_index("model")[list(metrics)]
    ax = scores.T.plot.bar(figsize=(9, 4), rot=0)
    ax.set_title(f"Model comparison ({split})")
    ax.set_ylabel("Score")
    ax.grid(True, axis="y")
    ax.legend(title="Model")
    plt.show()


def plot_confusion_matrices(models, x, y, title="test"):
    """Row-normalized confusion matrix for each model, side by side."""
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.5))
    for ax, (name, model) in zip(np.atleast_1d(axes), models.items()):
        ConfusionMatrixDisplay.from_predictions(
            y, model.predict(x), labels=range(NUM_CLASSES), normalize="true",
            display_labels=range(NUM_CLASSES), ax=ax, colorbar=False, values_format=".2f",
        )
        ax.set_title(name)
    fig.suptitle(f"Confusion matrices, normalized by true class ({title})")
    plt.tight_layout()
    plt.show()


def plot_pr_curves(models, x, y, classes=(1, 2), title="test"):
    """One-vs-rest precision-recall curve for each ET class (HW3 Part 1.3)."""
    fig, axes = plt.subplots(1, len(classes), figsize=(6 * len(classes), 4.5))
    for ax, k in zip(np.atleast_1d(axes), classes):
        for name, model in models.items():
            score = model.predict_proba(x)[:, k]
            precisions, recalls, _ = precision_recall_curve(y == k, score)
            ap = average_precision_score(y == k, score)
            ax.plot(recalls, precisions, label=f"{name} (AP={ap:.3f})")
        ax.axhline(np.mean(y == k), color="gray", linestyle=":", label="no skill")
        ax.set_title(f"Class {CLASS_NAMES[k]} ({title})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.show()


def plot_mlp_history(model):
    """Plot the HW4 loss curves for an MLP, including both steps of a two-step model."""
    while isinstance(model, PriorCorrected):
        model = model.model
    parts = ({"step 1": model.step1, "step 2": model.step2} if isinstance(model, TwoStepModel)
             else {"multi-class": model})
    for name, mlp in parts.items():
        history = mlp.history_
        display_error_curves(history["train_loss"], history["val_loss"],
                             title=f"MLP loss ({name}), best epoch {mlp.best_epoch_}")
