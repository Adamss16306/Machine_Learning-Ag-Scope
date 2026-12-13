"""Save confusion matrices and ROC curves from prediction tables."""

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


DISPLAY_NAMES = {
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "always_up": "Always UP",
    "train_majority": "Training majority",
    "previous_period": "Previous-period direction",
}


def save_evaluation_plots(predictions, output_dir):
    """Save a confusion-matrix grid and ROC figure per horizon."""

    if predictions.empty:
        raise ValueError("Prediction table is empty.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for horizon, frame in predictions.groupby(
        "horizon_days", sort=True
    ):
        groups = list(
            frame.groupby("model", sort=False)
        )

        columns = min(3, len(groups))
        rows = ceil(len(groups) / columns)

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(5 * columns, 4 * rows),
            squeeze=False,
        )

        for ax, (name, group) in zip(
            axes.ravel(), groups
        ):
            matrix = confusion_matrix(
                group["y_true"],
                group["y_pred"],
                labels=[0, 1],
            )

            ConfusionMatrixDisplay(
                matrix,
                display_labels=["NON-UP", "UP"],
            ).plot(
                ax=ax,
                cmap="Blues",
                colorbar=False,
            )

            ax.set_title(
                DISPLAY_NAMES.get(name, name)
            )

        for ax in axes.ravel()[len(groups):]:
            ax.set_visible(False)

        fig.suptitle(
            f"{int(horizon)}-day horizon: confusion matrices"
        )

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        path = output_dir / (
            f"confusion_{int(horizon)}d.png"
        )

        fig.savefig(
            path, dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        paths.append(path)

        fig, ax = plt.subplots(figsize=(8, 6))
        plotted = False

        for name, group in groups:
            if group["y_true"].nunique() != 2:
                continue

            fpr, tpr, _ = roc_curve(
                group["y_true"],
                group["score"],
            )

            auc = roc_auc_score(
                group["y_true"],
                group["score"],
            )

            label = DISPLAY_NAMES.get(name, name)

            ax.plot(
                fpr,
                tpr,
                label=f"{label} (AUC={auc:.3f})",
            )

            plotted = True

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            label="Random reference",
        )

        if not plotted:
            ax.text(
                0.5,
                0.5,
                "ROC undefined: only one actual class",
                ha="center",
            )

        ax.set(
            title=f"{int(horizon)}-day horizon: ROC curves",
            xlabel="False positive rate",
            ylabel="True positive rate",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )

        ax.legend(
            loc="lower right", fontsize=8
        )
        ax.grid(alpha=0.2)

        fig.tight_layout()

        path = output_dir / (
            f"roc_{int(horizon)}d.png"
        )

        fig.savefig(
            path, dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        paths.append(path)

    return paths