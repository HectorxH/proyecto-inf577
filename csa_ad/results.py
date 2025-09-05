# pyright: basic
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
sns.set_palette("colorblind")

classes = {
    "Q": [
        "Q2",
        "Q",
        "QX",
        "Q2X",
        "QSO RLoud flat radio sp.",
    ],
    "QR": ["QR2", "QR2X", "QRX", "QR"],
    "A": ["A2", "AX", "A", "A2X", "N", "G", "H", "HG", "3"],
    "AR": ["AR2X", "AR2", "AR", "ARX"],
    "B": [
        "BR2X",
        "BRX",
        "B",
        "B2X",
        "Blazar Uncertain Type",
        "BR2",
        "BR",
        "BL Lac",
        "BL Lac-galaxy dominated",
        "B2",
        "BX",
    ],
    "2": ["KX", "K2X", "K2", "K", "N2X", "NX", "N2"],
    "2R": ["KR", "KR2X", "KRX", "KR2", "NR2X", "NR2", "NRX", "NR"],
    "X": ["XHG", "X3G", "XG", "X", "X3HG", "X3", "XN"],
    "R": ["RX", "R", "R2", "R2X"],
}

zoom_percentiles = [0.01, 99.99]


def histogram(df, percentiles):
    mean_ll = df["mean_log_prob"].to_numpy()

    perc_values = np.percentile(mean_ll, percentiles)

    lower, upper = np.percentile(mean_ll, zoom_percentiles)
    zoomed_data = mean_ll[(mean_ll >= lower) & (mean_ll <= upper)]

    ax = sns.histplot(zoomed_data, bins=50)

    # Plot percentile lines
    for p, v in zip(percentiles, perc_values):
        plt.axvline(v, color="black", linestyle="--", label=f"{p}th percentile")
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    # Axis labels and formatting
    ax.set_xlabel("Mean Log-Likelihood", fontsize=14)
    ax.set_ylabel("# of sources", fontsize=14)
    plt.title("Distribution of Mean Log-Likelihood", fontsize=16)
    plt.tight_layout()

    # Remove top and right spines for a clean look
    sns.despine()

    # Optional: Save to file (e.g. for manuscript submission)
    plt.savefig("histogram.pdf", dpi=300)

    plt.show()


def histogram_by_class(df, selected_classes):
    ax = plt.gca()

    mean_ll = df["mean_log_prob"].to_numpy()
    lower, upper = np.percentile(mean_ll, zoom_percentiles)
    zoomed_data = mean_ll[(mean_ll >= lower) & (mean_ll <= upper)]
    bins = np.histogram_bin_edges(zoomed_data, bins=50)

    sns.histplot(
        zoomed_data,
        element="step",
        bins=bins,
        label="Full Data",
        fill=False,
        linewidth=2,
        ax=ax,
        stat="density",
    )
    for cls in selected_classes:
        filtered_df = df.filter(pl.col("catalog_class").is_in(classes[cls]))
        mean_ll = filtered_df["mean_log_prob"].to_numpy()
        if len(mean_ll) == 0:
            continue
        zoomed_data = mean_ll[(mean_ll >= lower) & (mean_ll <= upper)]
        sns.histplot(
            zoomed_data,
            element="step",
            bins=bins,
            fill=False,
            linewidth=2,
            label=cls,
            ax=ax,
            stat="density",
        )

    ax.set_xlabel("Mean Log-Likelihood", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    plt.title(
        f"Mean Log-Likelihood by Class: {', '.join(selected_classes)}", fontsize=16
    )
    plt.legend(title="Class")
    plt.tight_layout()
    sns.despine()
    plt.savefig("histogram_by_class.pdf", dpi=300)
    plt.show()


def plot_objects_per_class_at_percentile(df, percentile):
    threshold = np.percentile(df["mean_log_prob"].to_numpy(), percentile)

    filtered_df = df.filter(pl.col("mean_log_prob") <= threshold)

    fractions = {}
    for cls, members in classes.items():
        total = df.filter(pl.col("catalog_class").is_in(members)).height
        if total == 0:
            fractions[cls] = 0
            continue
        count = filtered_df.filter(pl.col("catalog_class").is_in(members)).height
        fractions[cls] = count / total

    sorted_items = sorted(fractions.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items)
    plt.bar(labels, values, color="C0")
    plt.xlabel("Class", fontsize=14)
    plt.ylabel("Fraction of anomalous sources", fontsize=14)
    plt.title(
        "Anomalous sources per class",
        fontsize=16,
    )
    plt.tight_layout()
    plt.savefig("objects_per_class_at_percentile.pdf", dpi=300)
    plt.show()


def plot_cumulative_candidates(df, df_with_cand):
    percentiles = np.linspace(0, 100, 101)
    thresholds = np.percentile(df["mean_log_prob"].to_numpy(), percentiles)

    cand_ll = df_with_cand["mean_log_prob"].to_numpy()
    counts = np.array([(cand_ll <= t).sum() for t in thresholds]) / len(df_with_cand)

    plt.plot(percentiles, counts, drawstyle="steps-post")
    plt.xlabel("Percentile threshold", fontsize=14)
    plt.ylabel("Fraction of candidates", fontsize=14)
    plt.title("Cumulative Distribution of Candidates", fontsize=16)
    plt.xlim(0, 100)
    plt.ylim(0, 1)
    plt.xticks(np.arange(0, 101, 10))
    plt.tight_layout()
    plt.savefig("cumulative_candidates.pdf", dpi=300)
    plt.show()


def plot_count_per_class(df):
    counts = {}
    for cls, members in classes.items():
        counts[cls] = df.filter(pl.col("catalog_class").is_in(members)).height

    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels, values = zip(*sorted_items)
    plt.bar(labels, values, color="C0")
    plt.xlabel("Class", fontsize=14)
    plt.ylabel("Count of sources", fontsize=14)
    plt.title("Number of sources per class", fontsize=16)
    plt.tight_layout()
    plt.savefig("counts_per_class.pdf", dpi=300)
    plt.show()


def main():
    df_eval = pl.scan_parquet("data/eval_probs2.parquet")
    df_obj = pl.scan_parquet("data/objects.parquet")
    df_cand = pl.scan_csv("data/promising_csagn.csv", separator="\t").drop("")

    df = df_eval.join(df_obj, on="oid")

    df_with_cand = (
        df.join(df_cand, left_on="oid", right_on="ID ZTF DR5")
        .select(
            "oid",
            "mean_log_prob",
            "Class",
            "ID ZTF alerts",
        )
        .sort("mean_log_prob")
        .collect(engine="streaming")
    )

    df = df.collect(engine="streaming")

    print(df)
    print(df.describe())

    print(df_with_cand)

    histogram(df, [1])
    histogram_by_class(df, ["Q", "B", "A"])
    plot_objects_per_class_at_percentile(df, 1)
    plot_cumulative_candidates(df, df_with_cand)
    plot_count_per_class(df)


if __name__ == "__main__":
    main()
