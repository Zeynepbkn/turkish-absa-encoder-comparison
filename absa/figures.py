"""Rapor grafikleri (plan §7): report.json içeriğinden PNG üretir; model çalıştırmaz."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Kategorik sıra sabit (renk modele bağlı, sıraya değil); ModernBERT-TR 5. slot
COLORS = {"berturk": "#257de0", "xlmr": "#f47230", "mmbert": "#00b894", "ytu": "#f2a600",
          "modernbert": "#ee7fac"}
NAMES = {"berturk": "BERTurk", "xlmr": "XLM-RoBERTa", "mmbert": "mmBERT", "ytu": "YTÜ (referans)",
         "modernbert": "ModernBERT-TR (ek)"}
ORDER = ["berturk", "xlmr", "mmbert", "ytu", "modernbert"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
POLARITY_NAMES = ["Olumsuz", "Nötr", "Olumlu"]


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped_bars(path, title, groups, systems, values, errors):
    """values[system][i]: i. grup; errors aynı biçimde (None = SD yok)."""
    fig, ax = plt.subplots(figsize=(9 if len(systems) <= 4 else 10.5, 4.2), dpi=150)
    width = 0.8 / len(systems)
    x = np.arange(len(groups))
    for k, system in enumerate(systems):
        position = x - 0.4 + width * (k + 0.5)
        sd = [e if e is not None else 0 for e in errors[system]]
        bars = ax.bar(position, values[system], width - 0.02, color=COLORS[system],
                      label=NAMES[system], yerr=sd, error_kw={"ecolor": TEXT, "lw": 1, "capsize": 2})
        for bar, value, spread in zip(bars, values[system], sd):
            ax.text(bar.get_x() + bar.get_width() / 2, value + spread + 0.012, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=7, color=TEXT, rotation=90)
    ax.set_xticks(x, groups, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, ncol=len(systems), loc="upper left", fontsize=8,
              bbox_to_anchor=(0, -0.08))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bootstrap_plot(path, bootstrap):
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.65 * len(bootstrap)), dpi=150)
    labels = []
    for i, (name, v) in enumerate(bootstrap.items()):
        a, b = name.split("-")
        labels.append(f"{NAMES[a]} − {NAMES[b]}")
        ax.plot([v["low"], v["high"]], [i, i], color=COLORS["berturk"], lw=2)
        ax.plot(v["difference"], i, "o", color=COLORS["berturk"], ms=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.text(v["high"] + 0.002, i, f"{v['difference']:+.3f}", va="center", fontsize=8,
                color=TEXT)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(labels)), labels, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("Uçtan uca F1 farkı (%98,3 bootstrap aralığı)", color=MUTED)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion_plot(path, matrices, systems):
    fig, axes = plt.subplots(1, len(systems), figsize=(3.1 * len(systems), 3.2), dpi=150)
    for ax, system in zip(axes, systems):
        matrix = np.array(matrices[system], dtype=float)
        rates = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{rates[i, j]:.2f}\n({matrix[i, j]:.0f})", ha="center",
                        va="center", fontsize=7, color="white" if rates[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(3), POLARITY_NAMES, fontsize=7)
        ax.set_yticks(range(3), POLARITY_NAMES, fontsize=7)
        ax.set_xlabel("Tahmin", fontsize=8, color=MUTED)
        ax.set_title(NAMES[system], fontsize=9, color=TEXT)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Gold", fontsize=8, color=MUTED)
    fig.suptitle("ASC karışıklık matrisi (gold hedefler, satır oranı; parantezde seed ort. sayı)",
                 fontsize=9, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_all(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    main = result["main"]
    systems = [s for s in ORDER if s in main]
    metrics = [("e2e_f1", "Uçtan uca F1"), ("ate_f1", "ATE F1"), ("asc_macro_f1", "ASC macro-F1")]
    grouped_bars(folder / "main_scores.png", "Test sonuçları (3 seed ort. ± SD)",
                 [t for _, t in metrics], systems,
                 {s: [main[s][k]["mean"] for k, _ in metrics] for s in systems},
                 {s: [main[s][k]["sd"] for k, _ in metrics] for s in systems})
    sub = result["subgroups"]
    groups = [("single", "Tek hedef"), ("multi_same", "Çoklu aynı"),
              ("multi_mixed", "Çoklu karışık"), ("negation", "Olumsuzluk")]
    groups += [(k, k[7:]) for k in sub["berturk"] if k.startswith("domain_")]
    grouped_bars(folder / "subgroups.png", "Alt gruplarda uçtan uca F1 (betimsel)",
                 [t for _, t in groups], systems,
                 {s: [sub[s][k]["e2e_f1"]["mean"] for k, _ in groups] for s in systems},
                 {s: [sub[s][k]["e2e_f1"]["sd"] for k, _ in groups] for s in systems})
    bootstrap_plot(folder / "bootstrap.png", {**result["bootstrap"],
                                              **result.get("bootstrap_extra", {})})
    confusion_plot(folder / "confusion.png", result["confusion_matrix"], systems)
