from __future__ import annotations
from typing import Iterable, Tuple, Any, Dict
from .base import PlotArtifact, Split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .style import get_plot_style


def _mpl_bar_style_kwargs() -> Dict[str, Any]:
    """Return Matplotlib kwargs for bar styling from the global plot style."""
    style = get_plot_style()
    kw: Dict[str, Any] = {}
    if style.face_color is not None:
        kw["color"] = style.face_color
    if style.edge_color is not None:
        kw["edgecolor"] = style.edge_color
    return kw

def scatter_features(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Create 3D scatter plots of the clustering features and cluster assignments.
    First figure shows only the 3D feature space.
    """

    arts: list[PlotArtifact] = []

    try:
        import numpy as np
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        # Make the figure a bit wider and less tall
        FIGSIZE_WIDE = (7.8, 4.2)

        # Feature matrix used for clustering (columns are 3 features, indices are time series labels)
        X_train = out["splits"][split]["X_train"]

        # Convert to DataFrame-like access if needed; ensure we have 3 columns
        if hasattr(X_train, "iloc"):
            x = X_train.iloc[:, 0].values
            y = X_train.iloc[:, 1].values
            z = X_train.iloc[:, 2].values
            idx = X_train.index
        else:
            # Assume numpy-like
            x = np.asarray(X_train)[:, 0]
            y = np.asarray(X_train)[:, 1]
            z = np.asarray(X_train)[:, 2]
            idx = None

        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, y, z, s=15)

        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_title("Features of training data")

        # No default zlabel; use a 2D label on the right side
        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,  # x,y in axes coordinates (0..1)
            "Feature 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        # Keep extra room on the right for the rotated z label
        fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

        arts.append(PlotArtifact(
            id=f"{split}_scatter_features".replace(" ", "_"),
            title="Features of training data",
            kind="scatter/features",
            split=split,
            fig=fig,
            lib="mpl",
        ))
    except Exception:
        pass

    return arts

def scatter_clustering(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    3D scatter plots of clustering with fixed, reproducible colors.
    -1 -> black
    0..50 -> categorical, clearly distinguishable
    51..200 -> continuous
    All colors are RGBA.
    Axes are fixed to [0, 1] on x, y, z.

    Additionally creates one extra scatter plot without any cluster coloring.
    """
    try:
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception:
        return []

    arts: list[PlotArtifact] = []

    # Make the figures a bit wider and less tall
    FIGSIZE_WIDE = (5.5, 4.8)

    LABEL_MIN = -1
    LABEL_MAX = 200

    # Build categorical colors for 0..50
    tab10 = list(plt.cm.get_cmap("tab10").colors)
    tab20 = list(plt.cm.get_cmap("tab20").colors)
    categorical = tab10 + tab20
    while len(categorical) < 51:
        categorical += tab20
    categorical = categorical[:51]

    # Fixed mapping label -> RGBA
    label_to_color: dict[int, tuple] = {}
    label_to_color[-1] = mcolors.to_rgba((0.0, 0.0, 0.0))  # noise

    for lab in range(0, 51):
        label_to_color[lab] = mcolors.to_rgba(categorical[lab])

    cont_cmap = plt.cm.get_cmap("nipy_spectral")
    for lab in range(51, LABEL_MAX + 1):
        t = (lab - 51) / max(1, LABEL_MAX - 51)
        label_to_color[lab] = cont_cmap(t)

    fallback_color = mcolors.to_rgba((0.5, 0.5, 0.5))

    df_cluster_train_dict = out["splits"][split].get("df_cluster_train", {}) or {}
    df_cluster_target_dict = out["splits"][split].get("df_cluster_target", {}) or {}

    def get_xyz(out_, split_):
        # Select the correct feature matrix depending on split name
        if split_ == "train":
            X = out_["splits"][split_]["X_train"]
        else:
            X = out_["splits"][split_]["X_target"]

        if hasattr(X, "iloc"):
            x_ = X.iloc[:, 0].to_numpy()
            y_ = X.iloc[:, 1].to_numpy()
            z_ = X.iloc[:, 2].to_numpy()
            feature_index_ = X.index
        else:
            X = np.asarray(X)
            x_ = X[:, 0]
            y_ = X[:, 1]
            z_ = X[:, 2]
            feature_index_ = None
        return x_, y_, z_, feature_index_

    def label_to_rgba(lab):
        try:
            li = int(lab)
        except Exception:
            return fallback_color
        if li < LABEL_MIN or li > LABEL_MAX:
            return fallback_color
        return label_to_color.get(li, fallback_color)

    x, y, z, feature_index = get_xyz(out, split)

    # Extra plot: scatter without any cluster coloring
    try:
        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, y, z, s=15)

        ax.set_xlabel("Principal Comp. 1")
        ax.set_ylabel("Principal Comp. 2")
        ax.set_title(f"Scatter (no cluster coloring) ({split})")

        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,
            "Principal Comp. 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        arts.append(PlotArtifact(
            id=f"scatter_plain_{split}".replace(" ", "_"),
            title=f"Scatter without cluster coloring ({split})",
            kind="scatter/cluster",
            split=split,
            fig=fig,
            lib="mpl",
        ))
    except Exception:
        pass

    # Train plots
    for predictor, df_cluster_train in df_cluster_train_dict.items():
        try:
            if hasattr(df_cluster_train, "reindex") and feature_index is not None:
                labels = (
                    df_cluster_train["label"]
                    .reindex(feature_index)  # align to X
                    .fillna(-1)              # missing -> noise
                    .astype(int)
                    .to_numpy()
                )
            else:
                labels = np.asarray(df_cluster_train["label"].to_numpy(), dtype=int)

            n = min(len(x), len(labels))
            x_ = x[:n]
            y_ = y[:n]
            z_ = z[:n]
            labels = labels[:n]

            colors = [label_to_rgba(lab) for lab in labels]

            fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(x_, y_, z_, c=colors, s=15)

            ax.set_xlabel("Principal Comp. 1")
            ax.set_ylabel("Principal Comp. 2")
            ax.set_title(f"Cluster Assignment for {predictor} ({split})")

            # No default zlabel; use a 2D label on the right side
            ax.set_zlabel("")
            ax.text2D(
                1.03, 0.5,
                "Principal Comp. 3",
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="left",
            )

            fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

            # Fixed axis limits
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_zlim(0, 1)
            ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

            # Keep a cubic 3D box; the overall figure is still wider
            try:
                ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass

            arts.append(PlotArtifact(
                id=f"scatter_train_{predictor}".replace(" ", "_"),
                title=f"Cluster Assignment train for {predictor}",
                kind="scatter/cluster",
                split=split,
                fig=fig,
                lib="mpl",
            ))
        except Exception:
            pass

    # Target plots
    for predictor, df_cluster_target in df_cluster_target_dict.items():
        try:
            if hasattr(df_cluster_target, "reindex") and feature_index is not None:
                labels = (
                    df_cluster_target["label"]
                    .reindex(feature_index)
                    .fillna(-1)
                    .astype(int)
                    .to_numpy()
                )
            else:
                labels = np.asarray(df_cluster_target["label"].to_numpy(), dtype=int)

            n = min(len(x), len(labels))
            x_ = x[:n]
            y_ = y[:n]
            z_ = z[:n]
            labels = labels[:n]

            colors = [label_to_rgba(lab) for lab in labels]

            fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(x_, y_, z_, c=colors, s=15)

            ax.set_xlabel("Principal Comp. 1")
            ax.set_ylabel("Principal Comp. 2")
            ax.set_title(f"Cluster Assignment for {predictor} ({split})")

            ax.set_zlabel("")
            ax.text2D(
                1.03, 0.5,
                "Principal Comp. 3",
                transform=ax.transAxes,
                rotation=90,
                va="center",
                ha="left",
            )

            fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_zlim(0, 1)
            ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

            try:
                ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass

            arts.append(PlotArtifact(
                id=f"scatter_target_{predictor}".replace(" ", "_"),
                title=f"Cluster Assignment target for {predictor}",
                kind="scatter/cluster",
                split=split,
                fig=fig,
                lib="mpl",
            ))
        except Exception:
            pass

    return arts


# def scatter_clustering(out: dict, split: Split) -> Iterable[PlotArtifact]:
#     """
#     3D scatter plots of clustering with fixed, reproducible colors.
#     -1 -> black
#     0..50 -> categorical, clearly distinguishable
#     51..200 -> continuous
#     All colors are RGBA.
#     Axes are fixed to [0, 1] on x, y, z.
#     """
#     try:
#         import numpy as np
#         import matplotlib.pyplot as plt
#         import matplotlib.colors as mcolors
#         from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
#     except Exception:
#         return []

#     arts: list[PlotArtifact] = []

#     # Make the figures a bit wider and less tall
#     FIGSIZE_WIDE = (5.5, 4.8)

#     LABEL_MIN = -1
#     LABEL_MAX = 200

#     # Build categorical colors for 0..50
#     tab10 = list(plt.cm.get_cmap("tab10").colors)
#     tab20 = list(plt.cm.get_cmap("tab20").colors)
#     categorical = tab10 + tab20
#     while len(categorical) < 51:
#         categorical += tab20
#     categorical = categorical[:51]

#     # Fixed mapping label -> RGBA
#     label_to_color: dict[int, tuple] = {}
#     label_to_color[-1] = mcolors.to_rgba((0.0, 0.0, 0.0))  # noise

#     for lab in range(0, 51):
#         label_to_color[lab] = mcolors.to_rgba(categorical[lab])

#     cont_cmap = plt.cm.get_cmap("nipy_spectral")
#     for lab in range(51, LABEL_MAX + 1):
#         t = (lab - 51) / max(1, LABEL_MAX - 51)
#         label_to_color[lab] = cont_cmap(t)

#     fallback_color = mcolors.to_rgba((0.5, 0.5, 0.5))

#     df_cluster_train_dict = out["splits"][split].get("df_cluster_train", {}) or {}
#     df_cluster_target_dict = out["splits"][split].get("df_cluster_target", {}) or {}

#     def get_xyz(out_, split_):
#         # Select the correct feature matrix depending on split name
#         if split_ == "train":
#             X = out_["splits"][split_]["X_train"]
#         else:
#             X = out_["splits"][split_]["X_target"]

#         if hasattr(X, "iloc"):
#             x_ = X.iloc[:, 0].to_numpy()
#             y_ = X.iloc[:, 1].to_numpy()
#             z_ = X.iloc[:, 2].to_numpy()
#             feature_index_ = X.index
#         else:
#             X = np.asarray(X)
#             x_ = X[:, 0]
#             y_ = X[:, 1]
#             z_ = X[:, 2]
#             feature_index_ = None
#         return x_, y_, z_, feature_index_

#     def label_to_rgba(lab):
#         try:
#             li = int(lab)
#         except Exception:
#             return fallback_color
#         if li < LABEL_MIN or li > LABEL_MAX:
#             return fallback_color
#         return label_to_color.get(li, fallback_color)

#     x, y, z, feature_index = get_xyz(out, split)

#     # Train plots
#     for predictor, df_cluster_train in df_cluster_train_dict.items():
#         try:
#             if hasattr(df_cluster_train, "reindex") and feature_index is not None:
#                 labels = (
#                     df_cluster_train["label"]
#                     .reindex(feature_index)  # align to X
#                     .fillna(-1)              # missing -> noise
#                     .astype(int)
#                     .to_numpy()
#                 )
#             else:
#                 labels = np.asarray(df_cluster_train["label"].to_numpy(), dtype=int)

#             n = min(len(x), len(labels))
#             x_ = x[:n]
#             y_ = y[:n]
#             z_ = z[:n]
#             labels = labels[:n]

#             colors = [label_to_rgba(lab) for lab in labels]

#             fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
#             ax = fig.add_subplot(111, projection="3d")
#             ax.scatter(x_, y_, z_, c=colors, s=15)

#             ax.set_xlabel("Principal Comp. 1")
#             ax.set_ylabel("Principal Comp. 2")
#             ax.set_title(f"Cluster Assignment for {predictor} ({split})")

#             # No default zlabel; use a 2D label on the right side
#             ax.set_zlabel("")
#             ax.text2D(
#                 1.03, 0.5,
#                 "Principal Comp. 3",
#                 transform=ax.transAxes,
#                 rotation=90,
#                 va="center",
#                 ha="left",
#             )

#             fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

#             # Fixed axis limits
#             ax.set_xlim(0, 1)
#             ax.set_ylim(0, 1)
#             ax.set_zlim(0, 1)
#             ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

#             # Keep a cubic 3D box; the overall figure is still wider
#             try:
#                 ax.set_box_aspect((1, 1, 1))
#             except Exception:
#                 pass

#             arts.append(PlotArtifact(
#                 id=f"scatter_train_{predictor}".replace(" ", "_"),
#                 title=f"Cluster Assignment train for {predictor}",
#                 kind="scatter/cluster",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             ))
#         except Exception:
#             pass

#     # Target plots
#     for predictor, df_cluster_target in df_cluster_target_dict.items():
#         try:
#             if hasattr(df_cluster_target, "reindex") and feature_index is not None:
#                 labels = (
#                     df_cluster_target["label"]
#                     .reindex(feature_index)
#                     .fillna(-1)
#                     .astype(int)
#                     .to_numpy()
#                 )
#             else:
#                 labels = np.asarray(df_cluster_target["label"].to_numpy(), dtype=int)

#             n = min(len(x), len(labels))
#             x_ = x[:n]
#             y_ = y[:n]
#             z_ = z[:n]
#             labels = labels[:n]

#             colors = [label_to_rgba(lab) for lab in labels]

#             fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
#             ax = fig.add_subplot(111, projection="3d")
#             ax.scatter(x_, y_, z_, c=colors, s=15)

#             ax.set_xlabel("Principal Comp. 1")
#             ax.set_ylabel("Principal Comp. 2")
#             ax.set_title(f"Cluster Assignment for {predictor} ({split})")

#             ax.set_zlabel("")
#             ax.text2D(
#                 1.03, 0.5,
#                 "Principal Comp. 3",
#                 transform=ax.transAxes,
#                 rotation=90,
#                 va="center",
#                 ha="left",
#             )

#             fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

#             ax.set_xlim(0, 1)
#             ax.set_ylim(0, 1)
#             ax.set_zlim(0, 1)
#             ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

#             try:
#                 ax.set_box_aspect((1, 1, 1))
#             except Exception:
#                 pass

#             arts.append(PlotArtifact(
#                 id=f"scatter_target_{predictor}".replace(" ", "_"),
#                 title=f"Cluster Assignment target for {predictor}",
#                 kind="scatter/cluster",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             ))
#         except Exception:
#             pass

#     return arts

def hist_clustering(out: dict, split: Split) -> Iterable[PlotArtifact]:
    from matplotlib.ticker import PercentFormatter  # local import for minimal changes

    arts: list[PlotArtifact] = []

    # train histograms (only if we are actually on train split)
    try:
        if split != "train":
            raise Exception()
        df_cluster_train_dict = out["splits"][split]["df_cluster_train"]
        for predictor, df_cluster_train in df_cluster_train_dict.items():
            labels = df_cluster_train["label"]
            counts = labels.value_counts().sort_index()

            scale = 0.9
            fig, ax = plt.subplots(figsize=(scale * 6.4, scale * 4.8))

            total = counts.values.sum()
            ys_perc = counts.values / total * 100 if total > 0 else counts.values.astype(float)

            n_categories = len(counts)

            # x positions for bars
            x_positions = range(n_categories)
            ax.bar(x_positions, ys_perc, **_mpl_bar_style_kwargs())

            # decide which x tick labels to show
            if n_categories > 20:
                # show only every second category
                tick_positions = list(range(0, n_categories, 2))
                tick_labels = [str(counts.index[i]) for i in tick_positions]
            else:
                tick_positions = list(range(n_categories))
                tick_labels = [str(x) for x in counts.index]

            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=90, ha="right")

            ax.set_xlabel("Cluster label")
            ax.set_ylabel("Percentage (%)")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            ax.set_title(f"Cluster assignment for {predictor} (Train)")

            arts.append(
                PlotArtifact(
                    id=f"{split}_hist_cluster_train_{predictor}".replace(" ", "_"),
                    title=f"Histogram cluster assignment train for {predictor}",
                    kind="hist/cluster",
                    split=split,
                    fig=fig,
                    lib="mpl",
                )
            )
    except Exception:
        pass

    # target histograms, but make sure we show all train labels
    try:
        df_cluster_target_dict = out["splits"][split]["df_cluster_target"]

        # try to get the train dict for label reference
        train_cluster_by_pred = out["splits"].get("train", {}).get("df_cluster_train", {})

        for predictor, df_cluster_target in df_cluster_target_dict.items():
            target_labels = df_cluster_target["label"]
            target_counts = target_labels.value_counts().sort_index()

            # get train labels for this predictor (if available)
            if predictor in train_cluster_by_pred:
                train_labels = train_cluster_by_pred[predictor]["label"]
                train_label_index = train_labels.value_counts().sort_index().index
                # reindex target counts to include all train labels
                target_counts = target_counts.reindex(train_label_index, fill_value=0)
            # else: keep target_counts as is

            fig, ax = plt.subplots()

            total = target_counts.values.sum()
            ys_perc = target_counts.values / total * 100 if total > 0 else target_counts.values.astype(float)

            n_categories = len(target_counts)

            # x positions for bars
            x_positions = range(n_categories)
            ax.bar(x_positions, ys_perc, **_mpl_bar_style_kwargs())

            # decide which x tick labels to show
            if n_categories > 20:
                # show only every second category
                tick_positions = list(range(0, n_categories, 2))
                tick_labels = [str(target_counts.index[i]) for i in tick_positions]
            else:
                tick_positions = list(range(n_categories))
                tick_labels = [str(x) for x in target_counts.index]

            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=90, ha="right")

            ax.set_xlabel("Cluster label")
            ax.set_ylabel("Percentage (%)")
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            ax.set_title(f"Cluster assignment for {predictor} (Test)")

            arts.append(
                PlotArtifact(
                    id=f"{split}_hist_cluster_target_{predictor}".replace(" ", "_"),
                    title=f"Histogram Cluster Assignment target for {predictor}",
                    kind="hist/cluster",
                    split=split,
                    fig=fig,
                    lib="mpl",
                )
            )
    except Exception:
        pass

    return arts


# def hist_clustering(out: dict, split: Split) -> Iterable[PlotArtifact]:

#     arts: list[PlotArtifact] = []

#     # train histograms (only if we are actually on train split)
#     try:
#         if split != "train":
#             raise Exception()
#         df_cluster_train_dict = out["splits"][split]["df_cluster_train"]
#         for predictor, df_cluster_train in df_cluster_train_dict.items():
#             labels = df_cluster_train["label"]
#             counts = labels.value_counts().sort_index()

#             scale = 0.9
#             fig, ax = plt.subplots(figsize=(scale*6.4, scale*4.8))
#             ys_perc = counts.values / counts.values.sum() * 100
#             n_categories = len(counts)

#             # x positions for bars
#             x_positions = range(n_categories)
#             ax.bar(x_positions, ys_perc, **_mpl_bar_style_kwargs())

#             # decide which x tick labels to show
#             if n_categories > 20:
#                 # show only every second category
#                 tick_positions = list(range(0, n_categories, 2))
#                 tick_labels = [str(counts.index[i]) for i in tick_positions]
#             else:
#                 tick_positions = list(range(n_categories))
#                 tick_labels = [str(x) for x in counts.index]

#             ax.set_xticks(tick_positions)
#             ax.set_xticklabels(tick_labels, rotation=90, ha="right")

#             ax.set_xlabel("Cluster label")
#             ax.set_ylabel("Count")
#             ax.set_title(f"Cluster assignment for {predictor} (Train)")

#             arts.append(PlotArtifact(
#                 id=f"{split}_hist_cluster_train_{predictor}".replace(" ", "_"),
#                 title=f"Histogram cluster assignment train for {predictor}",
#                 kind="hist/cluster",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             ))
#     except Exception:
#         pass

#     # target histograms, but make sure we show all train labels
#     try:
#         df_cluster_target_dict = out["splits"][split]["df_cluster_target"]

#         # try to get the train dict for label reference
#         train_cluster_by_pred = out["splits"].get("train", {}).get("df_cluster_train", {})

#         for predictor, df_cluster_target in df_cluster_target_dict.items():
#             target_labels = df_cluster_target["label"]
#             target_counts = target_labels.value_counts().sort_index()

#             # get train labels for this predictor (if available)
#             if predictor in train_cluster_by_pred:
#                 train_labels = train_cluster_by_pred[predictor]["label"]
#                 train_label_index = train_labels.value_counts().sort_index().index
#                 # reindex target counts to include all train labels
#                 target_counts = target_counts.reindex(train_label_index, fill_value=0)
#             # else: keep target_counts as is

#             fig, ax = plt.subplots()
#             ys_perc = target_counts.values / target_counts.values.sum() * 100
#             n_categories = len(target_counts)

#             # x positions for bars
#             x_positions = range(n_categories)
#             ax.bar(x_positions, ys_perc, **_mpl_bar_style_kwargs())

#             # decide which x tick labels to show
#             if n_categories > 20:
#                 # show only every second category
#                 tick_positions = list(range(0, n_categories, 2))
#                 tick_labels = [str(target_counts.index[i]) for i in tick_positions]
#             else:
#                 tick_positions = list(range(n_categories))
#                 tick_labels = [str(x) for x in target_counts.index]

#             ax.set_xticks(tick_positions)
#             ax.set_xticklabels(tick_labels, rotation=90, ha="right")

#             ax.set_xlabel("Cluster label")
#             ax.set_ylabel("Count")
#             ax.set_title(f"Cluster assignment for {predictor} (Test)")

#             arts.append(PlotArtifact(
#                 id=f"{split}_hist_cluster_target_{predictor}".replace(" ", "_"),
#                 title=f"Histogram Cluster Assignment target for {predictor}",
#                 kind="hist/cluster",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             ))
#     except Exception:
#         pass

#     return arts

def lineplot_clustering(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Plot one time series per octant in 3D feature space.
    For each octant, the time series whose feature vector is closest to the octant center is plotted.
    Additionally, the selected feature values from X_sel (rounded) are shown inside the plot.
    """

    arts: list[PlotArtifact] = []

    # feature matrix for 3D positioning
    df_X = out["splits"][split]["X_train"]
    # selected features to display (around 8 features)
    X_sel = out["splits"][split]["X_sel"]
    # time series values: columns are ts_labels, index are time stamps
    df_ts = out["splits"][split]["df"]

    if hasattr(df_X, "iloc"):
        X = df_X.iloc[:, :3].copy()
        ts_labels = df_X.index
    else:
        X = np.asarray(df_X)[:, :3]
        ts_labels = None

    if hasattr(df_X, "iloc"):
        x_vals = df_X.iloc[:, 0].values
        y_vals = df_X.iloc[:, 1].values
        z_vals = df_X.iloc[:, 2].values
    else:
        x_vals = X[:, 0]
        y_vals = X[:, 1]
        z_vals = X[:, 2]

    x_min, x_max = np.min(x_vals), np.max(x_vals)
    y_min, y_max = np.min(y_vals), np.max(y_vals)
    z_min, z_max = np.min(z_vals), np.max(z_vals)

    x_mid = 0.5 * (x_min + x_max)
    y_mid = 0.5 * (y_min + y_max)
    z_mid = 0.5 * (z_min + z_max)

    octants = []
    for xi, (xl, xh) in enumerate([(x_min, x_mid), (x_mid, x_max)]):
        for yi, (yl, yh) in enumerate([(y_min, y_mid), (y_mid, y_max)]):
            for zi, (zl, zh) in enumerate([(z_min, z_mid), (z_mid, z_max)]):
                name = f"PC1-{xi}_PC2-{yi}_PC3-{zi}"
                octants.append((name, (xl, xh), (yl, yh), (zl, zh)))

    for name, (xl, xh), (yl, yh), (zl, zh) in octants:
        in_oct = (
            (x_vals >= xl) & (x_vals <= xh) &
            (y_vals >= yl) & (y_vals <= yh) &
            (z_vals >= zl) & (z_vals <= zh)
        )
        idx_oct = np.where(in_oct)[0]

        if idx_oct.size == 0:
            continue

        cx = 0.5 * (xl + xh)
        cy = 0.5 * (yl + yh)
        cz = 0.5 * (zl + zh)
        center = np.array([cx, cy, cz])

        pts = np.column_stack([x_vals[idx_oct], y_vals[idx_oct], z_vals[idx_oct]])
        dists = np.linalg.norm(pts - center, axis=1)
        best_local_idx = idx_oct[np.argmin(dists)]

        if ts_labels is not None:
            ts_label = ts_labels[best_local_idx]
        else:
            ts_label = best_local_idx

        if ts_label not in df_ts.columns:
            ts_label_str = str(ts_label)
            if ts_label_str in df_ts.columns:
                ts_label = ts_label_str
            else:
                continue

        ts_values = df_ts[ts_label]

        fig, ax = plt.subplots()
        ax.plot(ts_values.index, ts_values.values)
        ax.set_title(f"Time series in octant {name}")
        ax.set_xlabel("t")
        ax.set_ylabel("y(t)")

        # add small feature text from X_sel
        try:
            # align X_sel to ts_label
            if ts_label in X_sel.index:
                sel_row = X_sel.loc[ts_label]
            elif str(ts_label) in X_sel.index:
                sel_row = X_sel.loc[str(ts_label)]
            else:
                sel_row = None

            if sel_row is not None:
                sel_row = sel_row.round(1)
                # start near top right inside axes
                y_pos = 0.98
                for feat_name, feat_val in sel_row.items():
                    ax.text(
                        0.99,
                        y_pos,
                        f"{feat_name}: {feat_val}",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=6,
                    )
                    y_pos -= 0.07  # move down a bit for next line
        except Exception:
            pass

        arts.append(PlotArtifact(
            id=f"{split}_line_{name}".replace(" ", "_"),
            title=f"Time series in octant {name}",
            kind="line/timeseries",
            split=split,
            fig=fig,
            lib="mpl",
        ))

    return arts

def scatter_clustering_pred(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Create 3D scatter plots similar to scatter_clustering(),
    but color points by prediction values instead of cluster labels.

    For each predictor/stat combination, create:
    - one aggregated plot across all fc_metrics
    - one plot per fc_metric
    """
    try:
        import matplotlib.colors as mcolors
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception:
        return []

    arts: list[PlotArtifact] = []
    FIGSIZE_WIDE = (5.5, 4.8)

    split_block = ((out or {}).get("splits") or {}).get(split, {}) or {}
    pred_dict = split_block.get("pred", {}) or {}
    df_cluster_train_dict = split_block.get("df_cluster_train", {}) or {}
    df_cluster_target_dict = split_block.get("df_cluster_target", {}) or {}

    if not isinstance(pred_dict, dict) or not pred_dict:
        return []

    stat_label_map = {
        "mean": "point",
        "lower": "int. low",
        "upper": "int. upper",
    }

    def get_xyz_and_index(out_: dict, split_: Split):
        if split_ == "train":
            X = out_["splits"][split_]["X_train"]
        else:
            X = out_["splits"][split_]["X_target"]

        if hasattr(X, "iloc"):
            x_ = X.iloc[:, 0].to_numpy()
            y_ = X.iloc[:, 1].to_numpy()
            z_ = X.iloc[:, 2].to_numpy()
            feature_index_ = X.index
        else:
            X = np.asarray(X)
            x_ = X[:, 0]
            y_ = X[:, 1]
            z_ = X[:, 2]
            feature_index_ = None
        return x_, y_, z_, feature_index_

    def _extract_stat_value(band, stat: str):
        v = None
        if isinstance(band, pd.DataFrame):
            if stat in band.columns and len(band) > 0:
                v = band[stat].iloc[0]
        elif isinstance(band, pd.Series):
            if stat in band.index:
                v = band.get(stat)
        elif isinstance(band, dict):
            v = band.get(stat)
        try:
            fv = float(v)
        except Exception:
            return None
        return fv if np.isfinite(fv) else None

    def list_fc_metrics_for_predictor(predictor: str) -> list[str]:
        ts_map = pred_dict.get(predictor, {}) or {}
        if not isinstance(ts_map, dict):
            return []
        metrics = set()
        for per_metric in ts_map.values():
            if isinstance(per_metric, dict):
                for fc_metric in per_metric.keys():
                    metrics.add(str(fc_metric))
        return sorted(metrics, key=str)

    def extract_pred_stat_series(predictor: str, stat: str, fc_metric: str | None = None) -> pd.Series:
        """
        Return one value per time series for predictor/stat.
        If fc_metric is None, aggregate across fc_metrics by mean.
        If fc_metric is set, only use that fc_metric.
        """
        ts_map = pred_dict.get(predictor, {}) or {}
        if not isinstance(ts_map, dict) or not ts_map:
            return pd.Series(dtype=float)

        out_vals: dict[object, float] = {}
        for ts_key, per_metric in ts_map.items():
            if not isinstance(per_metric, dict):
                continue

            vals: list[float] = []
            if fc_metric is None:
                metric_items = per_metric.items()
            else:
                metric_items = [(fc_metric, per_metric.get(fc_metric))]

            for _, band in metric_items:
                fv = _extract_stat_value(band, stat)
                if fv is not None:
                    vals.append(fv)

            if vals:
                out_vals[ts_key] = float(np.mean(vals))

        if not out_vals:
            return pd.Series(dtype=float)

        return pd.Series(out_vals, dtype=float)

    def aligned_values(series: pd.Series, feature_index) -> np.ndarray:
        if feature_index is not None and hasattr(series, "reindex"):
            return series.reindex(feature_index).to_numpy(dtype=float)
        return series.to_numpy(dtype=float)

    def draw_pred_scatter(
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        z_vals: np.ndarray,
        feature_index,
        predictor: str,
        stat: str,
        source_tag: str,
        fc_metric: str | None,
    ) -> None:
        stat_label = stat_label_map.get(stat, stat)
        series = extract_pred_stat_series(predictor, stat, fc_metric=fc_metric)
        if series.empty:
            return

        pred_vals = aligned_values(series, feature_index)
        n = min(len(x_vals), len(y_vals), len(z_vals), len(pred_vals))
        if n <= 0:
            return

        x_ = x_vals[:n]
        y_ = y_vals[:n]
        z_ = z_vals[:n]
        v_ = pred_vals[:n]

        masked_values = np.ma.masked_invalid(v_)

        cmap = plt.cm.get_cmap("viridis").copy()
        cmap.set_bad(color=(0.75, 0.75, 0.75, 1.0))

        # Fixed color scale for every plot
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=True)

        if fc_metric is None:
            fc_suffix = "aggregated"
            fc_tag = "agg"
            cbar_label = f"{stat_label} prediction (aggregated)"
        else:
            fc_suffix = str(fc_metric)
            fc_tag = f"fc_{str(fc_metric)}"
            cbar_label = f"{stat_label} Prediction ({fc_suffix})"

        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(x_, y_, z_, c=masked_values, cmap=cmap, norm=norm, s=15)

        cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.08)
        cbar.set_label(cbar_label)
        cbar.set_ticks(np.linspace(0.0, 1.0, 6))

        ax.set_xlabel("Principal Comp. 1")
        ax.set_ylabel("Principal Comp. 2")
        ax.set_title(f"{stat_label} Prediction of {predictor} ({split}, {source_tag}, {fc_suffix})")

        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,
            "Principal Comp. 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        fig.subplots_adjust(left=0.0, right=0.84, bottom=0.0, top=0.95)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        arts.append(
            PlotArtifact(
                id=f"scatter_pred_{source_tag}_{predictor}_{stat}_{fc_tag}_{split}".replace(" ", "_"),
                title=f"{stat_label} prediction ({source_tag}, {fc_suffix}) for {predictor}",
                kind="scatter/pred",
                split=split,
                fig=fig,
                lib="mpl",
            )
        )


    x, y, z, feature_index = get_xyz_and_index(out, split)

    try:
        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, y, z, s=15)

        ax.set_xlabel("Principal Comp. 1")
        ax.set_ylabel("Principal Comp. 2")
        ax.set_title(f"Scatter ({split})")

        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,
            "Principal Comp. 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        arts.append(
            PlotArtifact(
                id=f"scatter_pred_plain_{split}".replace(" ", "_"),
                title=f"Scatter ({split})",
                kind="scatter/pred",
                split=split,
                fig=fig,
                lib="mpl",
            )
        )
    except Exception:
        pass

    train_predictors = list(df_cluster_train_dict.keys()) if isinstance(df_cluster_train_dict, dict) else []
    target_predictors = list(df_cluster_target_dict.keys()) if isinstance(df_cluster_target_dict, dict) else []

    if not train_predictors and not target_predictors:
        target_predictors = list(pred_dict.keys())

    for predictor in train_predictors:
        predictor = str(predictor)
        fc_metrics = list_fc_metrics_for_predictor(predictor)
        for stat in ("mean", "lower", "upper"):
            try:
                draw_pred_scatter(x, y, z, feature_index, predictor, stat, "train", fc_metric=None)
            except Exception:
                pass
            for fc_metric in fc_metrics:
                try:
                    draw_pred_scatter(x, y, z, feature_index, predictor, stat, "train", fc_metric=fc_metric)
                except Exception:
                    pass

    for predictor in target_predictors:
        predictor = str(predictor)
        fc_metrics = list_fc_metrics_for_predictor(predictor)
        for stat in ("mean", "lower", "upper"):
            try:
                draw_pred_scatter(x, y, z, feature_index, predictor, stat, "target", fc_metric=None)
            except Exception:
                pass
            for fc_metric in fc_metrics:
                try:
                    draw_pred_scatter(x, y, z, feature_index, predictor, stat, "target", fc_metric=fc_metric)
                except Exception:
                    pass

    return arts

def scatter_clustering_pred_eval(out: dict, split: Split) -> Iterable[PlotArtifact]:
    """
    Create 3D scatter plots similar to scatter_clustering(),
    but color points by pred_eval values.

    For each predictor/pred_metric combination, create:
    - one aggregated plot across all fc_metrics
    - one plot per fc_metric
    """
    try:
        import matplotlib.colors as mcolors
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception:
        return []

    arts: list[PlotArtifact] = []
    FIGSIZE_WIDE = (5.5, 4.8)

    split_block = ((out or {}).get("splits") or {}).get(split, {}) or {}
    pred_eval_dict = split_block.get("pred_eval", {}) or {}
    df_cluster_train_dict = split_block.get("df_cluster_train", {}) or {}
    df_cluster_target_dict = split_block.get("df_cluster_target", {}) or {}

    if not isinstance(pred_eval_dict, dict) or not pred_eval_dict:
        return []

    def get_xyz_and_index(out_: dict, split_: Split):
        if split_ == "train":
            X = out_["splits"][split_]["X_train"]
        else:
            X = out_["splits"][split_]["X_target"]

        if hasattr(X, "iloc"):
            x_ = X.iloc[:, 0].to_numpy()
            y_ = X.iloc[:, 1].to_numpy()
            z_ = X.iloc[:, 2].to_numpy()
            feature_index_ = X.index
        else:
            X = np.asarray(X)
            x_ = X[:, 0]
            y_ = X[:, 1]
            z_ = X[:, 2]
            feature_index_ = None
        return x_, y_, z_, feature_index_

    def list_fc_metrics_for_pred_eval(predictor: str, pred_metric: str) -> list[str]:
        pm_block = ((pred_eval_dict.get(predictor) or {}).get(pred_metric)) or {}
        if not isinstance(pm_block, dict):
            return []
        return sorted([str(k) for k in pm_block.keys()], key=str)

    def _use_unit_interval_color_scale(pred_metric_name: str) -> bool:
        """
        Force colorbar to [0, 1] for absolute-error-like metrics.
        """
        m = str(pred_metric_name).strip().lower().replace("_", " ").replace("-", " ")
        return (
            "absolute error" in m
            or "abs error" in m
            or "mean absolute error" in m
            or "median absolute error" in m
            or "mae" in m
        )

    def extract_pred_eval_series(predictor: str, pred_metric: str, fc_metric: str | None = None) -> pd.Series:
        """
        Return one value per time series for predictor/pred_metric.
        If fc_metric is None, aggregate across fc_metrics by mean.
        If fc_metric is set, only use that fc_metric.
        """
        pm_block = ((pred_eval_dict.get(predictor) or {}).get(pred_metric)) or {}
        if not isinstance(pm_block, dict) or not pm_block:
            return pd.Series(dtype=float)

        ts_values: dict[object, list[float]] = {}

        if fc_metric is None:
            fc_items = pm_block.items()
        else:
            fc_items = [(fc_metric, pm_block.get(fc_metric, {}))]

        for _, ts_map in fc_items:
            if not isinstance(ts_map, dict):
                continue

            for ts_key, value in ts_map.items():
                try:
                    fv = float(value)
                except Exception:
                    continue
                if np.isfinite(fv):
                    ts_values.setdefault(ts_key, []).append(fv)

        if not ts_values:
            return pd.Series(dtype=float)

        return pd.Series({k: float(np.mean(vs)) for k, vs in ts_values.items()}, dtype=float)

    def aligned_values(series: pd.Series, feature_index) -> np.ndarray:
        if feature_index is not None and hasattr(series, "reindex"):
            return series.reindex(feature_index).to_numpy(dtype=float)
        return series.to_numpy(dtype=float)

    def draw_pred_eval_scatter(
        x_vals: np.ndarray,
        y_vals: np.ndarray,
        z_vals: np.ndarray,
        feature_index,
        predictor: str,
        pred_metric: str,
        source_tag: str,
        fc_metric: str | None,
    ) -> None:
        series = extract_pred_eval_series(predictor, pred_metric, fc_metric=fc_metric)
        if series.empty:
            return

        pred_eval_vals = aligned_values(series, feature_index)
        n = min(len(x_vals), len(y_vals), len(z_vals), len(pred_eval_vals))
        if n <= 0:
            return

        x_ = x_vals[:n]
        y_ = y_vals[:n]
        z_ = z_vals[:n]
        v_ = pred_eval_vals[:n]

        finite_mask = np.isfinite(v_)
        masked_values = np.ma.masked_invalid(v_)

        cmap = plt.cm.get_cmap("plasma").copy()
        cmap.set_bad(color=(0.75, 0.75, 0.75, 1.0))

        # Force [0, 1] colorbar for absolute-error-like metrics, otherwise use data range.
        if _use_unit_interval_color_scale(pred_metric):
            vmin, vmax = 0.0, 1.0
        else:
            if np.any(finite_mask):
                vmin = float(np.nanmin(v_[finite_mask]))
                vmax = float(np.nanmax(v_[finite_mask]))
                if np.isclose(vmin, vmax):
                    delta = 1e-9 if vmin == 0 else abs(vmin) * 1e-9
                    vmin -= delta
                    vmax += delta
            else:
                vmin, vmax = 0.0, 1.0

        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        if fc_metric is None:
            fc_suffix = "aggregated"
            fc_tag = "agg"
            cbar_label = f"{pred_metric} (aggregated)"
        else:
            fc_suffix = str(fc_metric)
            fc_tag = f"fc_{str(fc_metric)}"
            cbar_label = f"{pred_metric} ({fc_suffix})"

        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        sc = ax.scatter(x_, y_, z_, c=masked_values, cmap=cmap, norm=norm, s=15)

        cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.08)
        cbar.set_label(cbar_label)

        ax.set_xlabel("Principal Comp. 1")
        ax.set_ylabel("Principal Comp. 2")
        ax.set_title(f"{pred_metric} for {predictor} ({split}, {source_tag}, {fc_suffix})")

        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,
            "Principal Comp. 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        fig.subplots_adjust(left=0.0, right=0.84, bottom=0.0, top=0.95)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        arts.append(
            PlotArtifact(
                id=f"scatter_pred_eval_{source_tag}_{predictor}_{pred_metric}_{fc_tag}_{split}".replace(" ", "_"),
                title=f"{pred_metric} ({source_tag}, {fc_suffix}) for {predictor}",
                kind="scatter/pred_eval",
                split=split,
                fig=fig,
                lib="mpl",
            )
        )

    x, y, z, feature_index = get_xyz_and_index(out, split)

    try:
        fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(x, y, z, s=15)

        ax.set_xlabel("Principal Comp. 1")
        ax.set_ylabel("Principal Comp. 2")
        ax.set_title(f"Scatter (no pred_eval coloring) ({split})")

        ax.set_zlabel("")
        ax.text2D(
            1.03, 0.5,
            "Principal Comp. 3",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
        )

        fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)
        ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        arts.append(
            PlotArtifact(
                id=f"scatter_pred_eval_plain_{split}".replace(" ", "_"),
                title=f"Scatter without pred_eval coloring ({split})",
                kind="scatter/pred_eval",
                split=split,
                fig=fig,
                lib="mpl",
            )
        )
    except Exception:
        pass

    train_predictors = list(df_cluster_train_dict.keys()) if isinstance(df_cluster_train_dict, dict) else []
    target_predictors = list(df_cluster_target_dict.keys()) if isinstance(df_cluster_target_dict, dict) else []

    if not train_predictors and not target_predictors:
        target_predictors = list(pred_eval_dict.keys())

    for predictor in train_predictors:
        predictor = str(predictor)
        pred_metrics = sorted(list((pred_eval_dict.get(predictor) or {}).keys()), key=str)
        for pred_metric in pred_metrics:
            pred_metric = str(pred_metric)
            fc_metrics = list_fc_metrics_for_pred_eval(predictor, pred_metric)

            try:
                draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "train", fc_metric=None)
            except Exception:
                pass

            for fc_metric in fc_metrics:
                try:
                    draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "train", fc_metric=fc_metric)
                except Exception:
                    pass

    for predictor in target_predictors:
        predictor = str(predictor)
        pred_metrics = sorted(list((pred_eval_dict.get(predictor) or {}).keys()), key=str)
        for pred_metric in pred_metrics:
            pred_metric = str(pred_metric)
            fc_metrics = list_fc_metrics_for_pred_eval(predictor, pred_metric)

            try:
                draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "target", fc_metric=None)
            except Exception:
                pass

            for fc_metric in fc_metrics:
                try:
                    draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "target", fc_metric=fc_metric)
                except Exception:
                    pass

    return arts


# def scatter_clustering_pred_eval(out: dict, split: Split) -> Iterable[PlotArtifact]:
#     """
#     Create 3D scatter plots similar to scatter_clustering(),
#     but color points by pred_eval values.

#     For each predictor/pred_metric combination, create:
#     - one aggregated plot across all fc_metrics
#     - one plot per fc_metric
#     """
#     try:
#         import matplotlib.colors as mcolors
#         from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
#     except Exception:
#         return []

#     arts: list[PlotArtifact] = []
#     FIGSIZE_WIDE = (5.5, 4.8)

#     split_block = ((out or {}).get("splits") or {}).get(split, {}) or {}
#     pred_eval_dict = split_block.get("pred_eval", {}) or {}
#     df_cluster_train_dict = split_block.get("df_cluster_train", {}) or {}
#     df_cluster_target_dict = split_block.get("df_cluster_target", {}) or {}

#     if not isinstance(pred_eval_dict, dict) or not pred_eval_dict:
#         return []

#     def get_xyz_and_index(out_: dict, split_: Split):
#         if split_ == "train":
#             X = out_["splits"][split_]["X_train"]
#         else:
#             X = out_["splits"][split_]["X_target"]

#         if hasattr(X, "iloc"):
#             x_ = X.iloc[:, 0].to_numpy()
#             y_ = X.iloc[:, 1].to_numpy()
#             z_ = X.iloc[:, 2].to_numpy()
#             feature_index_ = X.index
#         else:
#             X = np.asarray(X)
#             x_ = X[:, 0]
#             y_ = X[:, 1]
#             z_ = X[:, 2]
#             feature_index_ = None
#         return x_, y_, z_, feature_index_

#     def list_fc_metrics_for_pred_eval(predictor: str, pred_metric: str) -> list[str]:
#         pm_block = ((pred_eval_dict.get(predictor) or {}).get(pred_metric)) or {}
#         if not isinstance(pm_block, dict):
#             return []
#         return sorted([str(k) for k in pm_block.keys()], key=str)

#     def extract_pred_eval_series(predictor: str, pred_metric: str, fc_metric: str | None = None) -> pd.Series:
#         """
#         Return one value per time series for predictor/pred_metric.
#         If fc_metric is None, aggregate across fc_metrics by mean.
#         If fc_metric is set, only use that fc_metric.
#         """
#         pm_block = ((pred_eval_dict.get(predictor) or {}).get(pred_metric)) or {}
#         if not isinstance(pm_block, dict) or not pm_block:
#             return pd.Series(dtype=float)

#         ts_values: dict[object, list[float]] = {}

#         if fc_metric is None:
#             fc_items = pm_block.items()
#         else:
#             fc_items = [(fc_metric, pm_block.get(fc_metric, {}))]

#         for _, ts_map in fc_items:
#             if not isinstance(ts_map, dict):
#                 continue

#             for ts_key, value in ts_map.items():
#                 try:
#                     fv = float(value)
#                 except Exception:
#                     continue
#                 if np.isfinite(fv):
#                     ts_values.setdefault(ts_key, []).append(fv)

#         if not ts_values:
#             return pd.Series(dtype=float)

#         return pd.Series({k: float(np.mean(vs)) for k, vs in ts_values.items()}, dtype=float)

#     def aligned_values(series: pd.Series, feature_index) -> np.ndarray:
#         if feature_index is not None and hasattr(series, "reindex"):
#             return series.reindex(feature_index).to_numpy(dtype=float)
#         return series.to_numpy(dtype=float)

#     def draw_pred_eval_scatter(
#         x_vals: np.ndarray,
#         y_vals: np.ndarray,
#         z_vals: np.ndarray,
#         feature_index,
#         predictor: str,
#         pred_metric: str,
#         source_tag: str,
#         fc_metric: str | None,
#     ) -> None:
#         series = extract_pred_eval_series(predictor, pred_metric, fc_metric=fc_metric)
#         if series.empty:
#             return

#         pred_eval_vals = aligned_values(series, feature_index)
#         n = min(len(x_vals), len(y_vals), len(z_vals), len(pred_eval_vals))
#         if n <= 0:
#             return

#         x_ = x_vals[:n]
#         y_ = y_vals[:n]
#         z_ = z_vals[:n]
#         v_ = pred_eval_vals[:n]

#         finite_mask = np.isfinite(v_)
#         masked_values = np.ma.masked_invalid(v_)

#         cmap = plt.cm.get_cmap("plasma").copy()
#         cmap.set_bad(color=(0.75, 0.75, 0.75, 1.0))

#         if np.any(finite_mask):
#             vmin = float(np.nanmin(v_[finite_mask]))
#             vmax = float(np.nanmax(v_[finite_mask]))
#             if np.isclose(vmin, vmax):
#                 delta = 1e-9 if vmin == 0 else abs(vmin) * 1e-9
#                 vmin -= delta
#                 vmax += delta
#         else:
#             vmin, vmax = 0.0, 1.0

#         norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

#         if fc_metric is None:
#             fc_suffix = "aggregated"
#             fc_tag = "agg"
#             cbar_label = f"{pred_metric} (aggregated)"
#         else:
#             fc_suffix = str(fc_metric)
#             fc_tag = f"fc_{str(fc_metric)}"
#             cbar_label = f"{pred_metric} ({fc_suffix})"

#         fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
#         ax = fig.add_subplot(111, projection="3d")
#         sc = ax.scatter(x_, y_, z_, c=masked_values, cmap=cmap, norm=norm, s=15)

#         cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.08)
#         cbar.set_label(cbar_label)

#         ax.set_xlabel("Principal Comp. 1")
#         ax.set_ylabel("Principal Comp. 2")
#         ax.set_title(f"{pred_metric} for {predictor} ({split}, {source_tag}, {fc_suffix})")

#         ax.set_zlabel("")
#         ax.text2D(
#             1.03, 0.5,
#             "Principal Comp. 3",
#             transform=ax.transAxes,
#             rotation=90,
#             va="center",
#             ha="left",
#         )

#         fig.subplots_adjust(left=0.0, right=0.84, bottom=0.0, top=0.95)

#         ax.set_xlim(0, 1)
#         ax.set_ylim(0, 1)
#         ax.set_zlim(0, 1)
#         ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

#         try:
#             ax.set_box_aspect((1, 1, 1))
#         except Exception:
#             pass

#         arts.append(
#             PlotArtifact(
#                 id=f"scatter_pred_eval_{source_tag}_{predictor}_{pred_metric}_{fc_tag}_{split}".replace(" ", "_"),
#                 title=f"{pred_metric} ({source_tag}, {fc_suffix}) for {predictor}",
#                 kind="scatter/pred_eval",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             )
#         )

#     x, y, z, feature_index = get_xyz_and_index(out, split)

#     try:
#         fig = plt.figure(figsize=FIGSIZE_WIDE, facecolor="white")
#         ax = fig.add_subplot(111, projection="3d")
#         ax.scatter(x, y, z, s=15)

#         ax.set_xlabel("Principal Comp. 1")
#         ax.set_ylabel("Principal Comp. 2")
#         ax.set_title(f"Scatter (no pred_eval coloring) ({split})")

#         ax.set_zlabel("")
#         ax.text2D(
#             1.03, 0.5,
#             "Principal Comp. 3",
#             transform=ax.transAxes,
#             rotation=90,
#             va="center",
#             ha="left",
#         )

#         fig.subplots_adjust(left=0.0, right=0.8, bottom=0.0, top=0.95)

#         ax.set_xlim(0, 1)
#         ax.set_ylim(0, 1)
#         ax.set_zlim(0, 1)
#         ax.auto_scale_xyz([0, 1], [0, 1], [0, 1])

#         try:
#             ax.set_box_aspect((1, 1, 1))
#         except Exception:
#             pass

#         arts.append(
#             PlotArtifact(
#                 id=f"scatter_pred_eval_plain_{split}".replace(" ", "_"),
#                 title=f"Scatter without pred_eval coloring ({split})",
#                 kind="scatter/pred_eval",
#                 split=split,
#                 fig=fig,
#                 lib="mpl",
#             )
#         )
#     except Exception:
#         pass

#     train_predictors = list(df_cluster_train_dict.keys()) if isinstance(df_cluster_train_dict, dict) else []
#     target_predictors = list(df_cluster_target_dict.keys()) if isinstance(df_cluster_target_dict, dict) else []

#     if not train_predictors and not target_predictors:
#         target_predictors = list(pred_eval_dict.keys())

#     for predictor in train_predictors:
#         predictor = str(predictor)
#         pred_metrics = sorted(list((pred_eval_dict.get(predictor) or {}).keys()), key=str)
#         for pred_metric in pred_metrics:
#             pred_metric = str(pred_metric)
#             fc_metrics = list_fc_metrics_for_pred_eval(predictor, pred_metric)

#             try:
#                 draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "train", fc_metric=None)
#             except Exception:
#                 pass

#             for fc_metric in fc_metrics:
#                 try:
#                     draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "train", fc_metric=fc_metric)
#                 except Exception:
#                     pass

#     for predictor in target_predictors:
#         predictor = str(predictor)
#         pred_metrics = sorted(list((pred_eval_dict.get(predictor) or {}).keys()), key=str)
#         for pred_metric in pred_metrics:
#             pred_metric = str(pred_metric)
#             fc_metrics = list_fc_metrics_for_pred_eval(predictor, pred_metric)

#             try:
#                 draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "target", fc_metric=None)
#             except Exception:
#                 pass

#             for fc_metric in fc_metrics:
#                 try:
#                     draw_pred_eval_scatter(x, y, z, feature_index, predictor, pred_metric, "target", fc_metric=fc_metric)
#                 except Exception:
#                     pass

#     return arts
