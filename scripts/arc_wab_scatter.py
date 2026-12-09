"""Plot predicted against measured WAB-R AQ for the held-out ARC cases."""

from project_paths import WAB_RESULTS

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPORT = Path(str(WAB_RESULTS / "DenseNet121_v1" / "test_report.json"))
OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "arc_wab_aq_gercek_tahmin.png"


def localized(value, places):
    return f"{value:.{places}f}".replace(".", ",")


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    real = np.array([row["wab_aq_real"] for row in report["cases"]])
    predicted = np.array([row["wab_aq_predicted"] for row in report["cases"]])
    if len(real) != report["test_count"] or len(real) != 31:
        raise ValueError("Expected 31 held-out WAB-R AQ predictions")

    ink = "#14213a"
    muted = "#516581"
    figure = plt.figure(figsize=(7.3, 7.8), facecolor="#f4f7fb")
    ax = figure.add_axes((.153, .132, .73, .685), facecolor="white")
    figure.text(.122, .955, "WAB-R AQ puanı tahmini", va="top", color=ink,
                fontsize=20, weight="bold")
    correlation = localized(report["pearson_r"], 3) if report["pearson_r"] is not None else "hesaplanamadı"
    error = localized(report["mae_points"], 1)
    figure.text(.122, .902, f"31 ARC test hastası   ·   MAE {error} puan   ·   Pearson r {correlation}",
                va="top", fontsize=10.5, color=muted)
    ax.plot((0, 100), (0, 100), color="#a46a28", linestyle="--", linewidth=1.25, label="Tahmin = gerçek puan")
    ax.scatter(real, predicted, color="#117b9c", s=42, alpha=.83, edgecolors="white", linewidth=.5,
               label="Bir hasta", zorder=3)
    ax.set_aspect("equal")
    ax.set(xlim=(0, 100), ylim=(0, 100),
           xlabel="Gerçek WAB-R AQ puanı", ylabel="Modelin tahmin ettiği WAB-R AQ puanı")
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(linewidth=.6, color="#e1e7ef")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=9)
    figure.text(.122, .053, "Girdiler uzman maskesi, inme sırasındaki yaş, cinsiyet ve lezyon hacmidir.",
                fontsize=8.7, color=muted)
    OUTPUT.parent.mkdir(exist_ok=True)
    figure.savefig(OUTPUT, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
