# -*- coding: utf-8 -*-


import os
import glob
import json
import textwrap
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


RESULT_ROOT = "ABLATION_RESULTS"
PLOT_DIR = os.path.join(RESULT_ROOT, "plots_clean")
CSV_DIR = os.path.join(RESULT_ROOT, "csv_exports")

DPI = 300


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.unicode_minus": False,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def wrap_label(s, width=24):
    s = str(s)
    s = s.replace("_", " ")
    return "\n".join(textwrap.wrap(s, width=width))


def short_label(s, max_len=45):
    s = str(s)
    if len(s) <= max_len:
        return s
    return s[:max_len] + "..."


def save_fig(fig, path_no_ext):
    ensure_dir(os.path.dirname(path_no_ext))

    png_path = path_no_ext + ".png"
    pdf_path = path_no_ext + ".pdf"

    fig.savefig(png_path, bbox_inches="tight", dpi=DPI)
    fig.savefig(pdf_path, bbox_inches="tight")

    plt.close(fig)

    print(f"[FIG] {png_path}")
    print(f"[FIG] {pdf_path}")


def save_csv(df, path):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[CSV] {path}")


def collect_result_jsons(result_root):
    files = glob.glob(os.path.join(result_root, "**", "result.json"), recursive=True)

    summary_rows = []
    detail_rows = []

    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
        except Exception as e:
            print(f"[WARN] Failed to read {f}: {e}")
            continue

        rel_path = os.path.relpath(f, result_root)
        parts = rel_path.split(os.sep)


        dataset_from_path = parts[0] if len(parts) >= 1 else data.get("dataset", "")
        group_from_path = parts[1] if len(parts) >= 2 else ""

        dataset = data.get("dataset", dataset_from_path)
        experiment_group = group_from_path
        config_name = data.get("config_name", "")
        miou = float(data.get("miou", np.nan))
        num_samples = int(data.get("num_samples", 0))
        cfg = data.get("config", {})

        row = {
            "dataset": dataset,
            "experiment_group": experiment_group,
            "config_name": config_name,
            "miou": miou,
            "num_samples": num_samples,
            "result_json": f,
        }

        for k, v in cfg.items():
            row[k] = v

        summary_rows.append(row)

        for d in data.get("details", []):
            detail_rows.append({
                "dataset": dataset,
                "experiment_group": experiment_group,
                "config_name": config_name,
                "filename": d.get("filename", ""),
                "iou": float(d.get("iou", np.nan)),
            })

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    return summary_df, detail_df


def export_csv(summary_df, detail_df):
    save_csv(summary_df, os.path.join(CSV_DIR, "all_result_json_summary.csv"))

    if not detail_df.empty:
        save_csv(detail_df, os.path.join(CSV_DIR, "all_per_image_iou_details.csv"))

    best_by_group = (
        summary_df.sort_values("miou", ascending=False)
        .groupby(["dataset", "experiment_group"], as_index=False)
        .first()
    )
    save_csv(best_by_group, os.path.join(CSV_DIR, "best_result_by_group.csv"))

    top20 = summary_df.sort_values("miou", ascending=False).head(20)
    save_csv(top20, os.path.join(CSV_DIR, "top20_overall_results.csv"))

    for group in sorted(summary_df["experiment_group"].dropna().unique()):
        sub = summary_df[summary_df["experiment_group"] == group].copy()
        if not sub.empty:
            safe_name = group.replace(" ", "_")
            save_csv(sub, os.path.join(CSV_DIR, f"{safe_name}_summary.csv"))


def plot_all_ranking(summary_df):
    if summary_df.empty:
        return

    df = summary_df.sort_values("miou", ascending=True).copy()
    df["label"] = df["experiment_group"] + " | " + df["config_name"]
    df["label"] = df["label"].apply(lambda x: short_label(x, 60))

    n = len(df)
    fig_h = max(10, n * 0.28)
    fig_w = 14

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    colors = []
    for g in df["experiment_group"]:
        if "Table1" in g:
            colors.append("#4C78A8")
        elif "Table2" in g:
            colors.append("#59A14F")
        elif "Table3" in g:
            colors.append("#F28E2B")
        elif "Hyperparameter" in g:
            colors.append("#B07AA1")
        else:
            colors.append("#999999")

    ax.barh(df["label"], df["miou"], color=colors, alpha=0.9)

    ax.set_xlabel("mIoU")
    ax.set_title("All Ablation Results Ranked by mIoU")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    x_max = df["miou"].max()
    ax.set_xlim(0, min(1.0, x_max + 0.08))

    for i, v in enumerate(df["miou"]):
        ax.text(v + 0.003, i, f"{v:.4f}", va="center", fontsize=8)

    save_fig(fig, os.path.join(PLOT_DIR, "all_ablation_miou_ranking"))


def plot_single_group_bar(summary_df):
    if summary_df.empty:
        return

    groups = [
        "Table1_Overall_Pipeline",
        "Table2_SAM2_Module",
        "Table3_Negative_Point",
    ]

    for group in groups:
        df = summary_df[summary_df["experiment_group"] == group].copy()
        if df.empty:
            continue

        df = df.sort_values("config_name", ascending=False)

        n = len(df)
        fig_h = max(4.8, n * 0.55)
        fig_w = 10

        fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

        labels = [wrap_label(x, 32) for x in df["config_name"]]
        bars = ax.barh(labels, df["miou"], color="#4C78A8", alpha=0.9)

        ax.set_xlabel("mIoU")
        ax.set_title(f"{group} - mIoU Comparison")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

        x_max = df["miou"].max()
        ax.set_xlim(0, min(1.0, x_max + 0.08))

        for bar, value in zip(bars, df["miou"]):
            ax.text(
                value + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}",
                va="center",
                fontsize=9,
            )

        save_fig(fig, os.path.join(PLOT_DIR, f"{group}_miou_barh"))


def plot_tables_combined_vertical(summary_df):
    groups = [
        "Table1_Overall_Pipeline",
        "Table2_SAM2_Module",
        "Table3_Negative_Point",
    ]

    existing_groups = [
        g for g in groups
        if not summary_df[summary_df["experiment_group"] == g].empty
    ]

    if len(existing_groups) == 0:
        return

    fig_h = 5.2 * len(existing_groups)
    fig_w = 12

    fig, axes = plt.subplots(
        len(existing_groups),
        1,
        figsize=(fig_w, fig_h),
        constrained_layout=True,
    )

    if len(existing_groups) == 1:
        axes = [axes]

    color_map = {
        "Table1_Overall_Pipeline": "#4C78A8",
        "Table2_SAM2_Module": "#59A14F",
        "Table3_Negative_Point": "#F28E2B",
    }

    global_max = summary_df[
        summary_df["experiment_group"].isin(existing_groups)
    ]["miou"].max()

    for ax, group in zip(axes, existing_groups):
        df = summary_df[summary_df["experiment_group"] == group].copy()
        df = df.sort_values("config_name", ascending=False)

        labels = [wrap_label(x, 34) for x in df["config_name"]]

        bars = ax.barh(
            labels,
            df["miou"],
            color=color_map.get(group, "#4C78A8"),
            alpha=0.9,
        )

        ax.set_title(group)
        ax.set_xlabel("mIoU")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_xlim(0, min(1.0, global_max + 0.08))

        for bar, value in zip(bars, df["miou"]):
            ax.text(
                value + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.4f}",
                va="center",
                fontsize=8,
            )

    fig.suptitle("Table1 / Table2 / Table3 Ablation Comparison", fontsize=15)

    save_fig(fig, os.path.join(PLOT_DIR, "Table1_Table2_Table3_combined_vertical"))


def plot_hyperparameter_sensitivity_2x2(summary_df):
    df = summary_df[
        summary_df["experiment_group"] == "Hyperparameter_Sensitivity"
    ].copy()

    if df.empty:
        return

    specs = [
        {
            "prefix": "H_neg_dist_ratio_",
            "param": "neg_dist_ratio",
            "title": "Negative point distance ratio",
            "xlabel": "neg_dist_ratio",
            "color": "#4C78A8",
        },
        {
            "prefix": "H_min_area_",
            "param": "min_area",
            "title": "Minimum component area",
            "xlabel": "min_area",
            "color": "#F28E2B",
        },
        {
            "prefix": "H_max_components_",
            "param": "max_components",
            "title": "Maximum components",
            "xlabel": "max_components",
            "color": "#59A14F",
        },
        {
            "prefix": "H_edge_area_",
            "param": "edge_area_threshold",
            "title": "Edge area threshold",
            "xlabel": "edge_area_threshold",
            "color": "#B07AA1",
        },
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        constrained_layout=True,
    )

    axes = axes.reshape(-1)

    y_min = df["miou"].min()
    y_max = df["miou"].max()
    y_pad = max(0.01, (y_max - y_min) * 0.15)

    for ax, spec in zip(axes, specs):
        sub = df[
            df["config_name"].astype(str).str.startswith(spec["prefix"])
        ].copy()

        if sub.empty or spec["param"] not in sub.columns:
            ax.axis("off")
            continue

        sub[spec["param"]] = sub[spec["param"]].astype(float)
        sub = sub.sort_values(spec["param"])

        ax.plot(
            sub[spec["param"]],
            sub["miou"],
            marker="o",
            markersize=6,
            linewidth=2,
            color=spec["color"],
        )

        ax.set_title(spec["title"])
        ax.set_xlabel(spec["xlabel"])
        ax.set_ylabel("mIoU")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(max(0, y_min - y_pad), min(1.0, y_max + y_pad))

        for x, y in zip(sub[spec["param"]], sub["miou"]):
            ax.annotate(
                f"{y:.4f}",
                xy=(x, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    fig.suptitle("Hyperparameter Sensitivity Analysis", fontsize=15)

    save_fig(fig, os.path.join(PLOT_DIR, "hyperparameter_sensitivity_2x2"))


def plot_score_iou_heatmap(summary_df):
    df = summary_df[
        (summary_df["experiment_group"] == "Hyperparameter_Sensitivity")
        &
        (summary_df["config_name"].astype(str).str.startswith("H_score_"))
    ].copy()

    if df.empty:
        return

    df["score_threshold"] = df["score_threshold"].astype(float)
    df["iou_threshold"] = df["iou_threshold"].astype(float)

    pivot = df.pivot_table(
        index="iou_threshold",
        columns="score_threshold",
        values="miou",
        aggfunc="mean",
    )

    pivot = pivot.sort_index()
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    save_csv(
        pivot.reset_index(),
        os.path.join(CSV_DIR, "score_iou_threshold_heatmap_matrix.csv"),
    )

    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)

    im = ax.imshow(
        pivot.values,
        cmap="viridis",
        aspect="auto",
        origin="lower",
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("mIoU")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))

    ax.set_xticklabels([f"{x:.2f}" for x in pivot.columns])
    ax.set_yticklabels([f"{x:.2f}" for x in pivot.index])

    ax.set_xlabel("Score threshold")
    ax.set_ylabel("IoU threshold")
    ax.set_title("Score threshold × IoU threshold")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            if not np.isnan(value):
                ax.text(
                    j,
                    i,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )

    save_fig(fig, os.path.join(PLOT_DIR, "score_iou_threshold_heatmap"))


def plot_per_image_iou_boxplot(detail_df):
    if detail_df.empty:
        return

    groups = [
        "Table1_Overall_Pipeline",
        "Table2_SAM2_Module",
        "Table3_Negative_Point",
    ]

    existing_groups = [
        g for g in groups
        if not detail_df[detail_df["experiment_group"] == g].empty
    ]

    if len(existing_groups) == 0:
        return

    fig_h = 5.2 * len(existing_groups)
    fig_w = 13

    fig, axes = plt.subplots(
        len(existing_groups),
        1,
        figsize=(fig_w, fig_h),
        constrained_layout=True,
    )

    if len(existing_groups) == 1:
        axes = [axes]

    for ax, group in zip(axes, existing_groups):
        sub = detail_df[detail_df["experiment_group"] == group].copy()

        configs = sorted(sub["config_name"].unique())
        data = [
            sub[sub["config_name"] == c]["iou"].dropna().values
            for c in configs
        ]

        labels = [wrap_label(c, 20) for c in configs]

        ax.boxplot(
            data,
            labels=labels,
            showmeans=True,
            patch_artist=True,
            boxprops=dict(facecolor="#D9EAF7", color="#4C78A8"),
            medianprops=dict(color="#E15759", linewidth=1.5),
            meanprops=dict(marker="o", markerfacecolor="#59A14F", markeredgecolor="#59A14F"),
        )

        ax.set_title(group)
        ax.set_ylabel("Per-image IoU")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", rotation=0)

    fig.suptitle("Per-image IoU Distribution", fontsize=15)

    save_fig(fig, os.path.join(PLOT_DIR, "Table1_Table2_Table3_per_image_iou_boxplot"))


def plot_best_config_per_image(summary_df, detail_df, max_images=60):
    if summary_df.empty or detail_df.empty:
        return

    best = summary_df.sort_values("miou", ascending=False).iloc[0]

    group = best["experiment_group"]
    config = best["config_name"]

    df = detail_df[
        (detail_df["experiment_group"] == group)
        &
        (detail_df["config_name"] == config)
    ].copy()

    if df.empty:
        return

    df = df.sort_values("iou", ascending=True)

    if len(df) > max_images:
        low = df.head(max_images // 2)
        high = df.tail(max_images // 2)
        df_plot = pd.concat([low, high], axis=0)
        title_extra = f"Top/Bottom {max_images} images"
    else:
        df_plot = df
        title_extra = "All images"

    labels = [short_label(x, 28) for x in df_plot["filename"]]

    fig_h = max(8, len(df_plot) * 0.23)
    fig_w = 12

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    ax.barh(labels, df_plot["iou"], color="#76B7B2", alpha=0.9)

    ax.set_xlabel("IoU")
    ax.set_title(
        f"Best configuration per-image IoU\n"
        f"{group} | {config} | mIoU={best['miou']:.4f} | {title_extra}"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_xlim(0, 1.0)

    save_fig(fig, os.path.join(PLOT_DIR, "best_config_per_image_iou"))


def main():
    ensure_dir(PLOT_DIR)
    ensure_dir(CSV_DIR)

    print("=" * 80)
    print("[START] Clean ablation plotting")
    print(f"Input : {RESULT_ROOT}")
    print(f"Plots : {PLOT_DIR}")
    print(f"CSV   : {CSV_DIR}")
    print("=" * 80)

    summary_df, detail_df = collect_result_jsons(RESULT_ROOT)

    if summary_df.empty:
        print("[ERROR] 没有找到 result.json")
        print("请先运行:")
        print("    python ablation_study_runner.py")
        return

    print(f"[INFO] summary rows    : {len(summary_df)}")
    print(f"[INFO] per-image rows  : {len(detail_df)}")

    export_csv(summary_df, detail_df)

    plot_all_ranking(summary_df)
    plot_single_group_bar(summary_df)
    plot_tables_combined_vertical(summary_df)
    plot_hyperparameter_sensitivity_2x2(summary_df)
    plot_score_iou_heatmap(summary_df)
    plot_per_image_iou_boxplot(detail_df)
    plot_best_config_per_image(summary_df, detail_df)

    print("=" * 80)
    print("[DONE] Clean plots generated.")
    print("=" * 80)


if __name__ == "__main__":
    main()
