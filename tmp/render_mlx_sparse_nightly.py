from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


ROWS = [
    ("Llama 3.1 8B", "fp16", 6.187009567177147, 0.6070503883688508, 0.6419313488107107),
    ("Llama 3.1 8B", "dense+w2", 2030113.0365399765, 0.2562238597888867, 0.24654607605754167),
    ("Llama 3.1 8B", "dense+w4", 6.669557521719687, 0.5889265086636128, 0.620780515596069),
    ("Llama 3.1 8B", "magnitude 1:4+w4", 946164.6966701137, 0.25632344154550885, 0.2419883207520296),
    ("Llama 3.1 8B", "magnitude 2:4+w4", 661.7340155420391, 0.3401712806213902, 0.23807149978635522),
    ("Llama 3.1 8B", "sparsegpt 1:4+w4", 2139.233863039723, 0.264389563831906, 0.2338698191140863),
    ("Llama 3.1 8B", "sparsegpt 2:4+w4", 13.564306780788506, 0.38767177853017326, 0.30088306509044294),
    ("Llama 3.1 8B", "spinquant+sparsegpt 1:4+w4", 308194.9477881962, 0.2560246962756423, 0.23394103404073494),
    ("Llama 3.1 8B", "spinquant+sparsegpt 2:4+w4", 24.12611652479854, 0.2666799442342163, 0.22981056829511465),
    ("Llama 3.2 3B", "fp16", 7.767751000218793, 0.5580561641107349, 0.5510611024070645),
    ("Llama 3.2 3B", "dense+w2", 810604.941189074, 0.25403306114319857, 0.2689075630252101),
    ("Llama 3.2 3B", "dense+w4", 8.289554951853875, 0.5424218283210516, 0.5347528842045293),
    ("Llama 3.2 3B", "magnitude 1:4+w4", 678345.175717429, 0.2557259510057757, 0.25452214784218774),
    ("Llama 3.2 3B", "magnitude 2:4+w4", 792.7741481342038, 0.2900816570404302, 0.2293832787352229),
    ("Llama 3.2 3B", "sparsegpt 1:4+w4", 1158.948949020087, 0.26199960167297354, 0.23529411764705882),
    ("Llama 3.2 3B", "sparsegpt 2:4+w4", 17.986909269579964, 0.3565026887074288, 0.2324455205811138),
    ("Llama 3.2 3B", "spinquant+sparsegpt 1:4+w4", 23237.208107761555, 0.2582154949213304, 0.23052271756160092),
    ("Llama 3.2 3B", "spinquant+sparsegpt 2:4+w4", 26.299860483108382, 0.31666998605855406, 0.23116365190143853),
    ("Llama 3.2 1B", "fp16", 9.699975400486787, 0.48157737502489545, 0.38384845463609174),
    ("Llama 3.2 1B", "dense+w2", 1811626.328895816, 0.255327623979287, 0.22945449366187154),
    ("Llama 3.2 1B", "dense+w4", 11.100384879167663, 0.4630551682931687, 0.3294402506765418),
    ("Llama 3.2 1B", "magnitude 1:4+w4", 156147.66772908825, 0.25473013343955386, 0.25210084033613445),
    ("Llama 3.2 1B", "magnitude 2:4+w4", 6668.331013942889, 0.26468830910177255, 0.23700327588662584),
    ("Llama 3.2 1B", "sparsegpt 1:4+w4", 10142.227440782715, 0.26020713005377416, 0.23878364905284147),
    ("Llama 3.2 1B", "sparsegpt 2:4+w4", 33.25282477990513, 0.2951603266281617, 0.22973935336846604),
    ("Llama 3.2 1B", "spinquant+sparsegpt 1:4+w4", 105603.53959739085, 0.25980880302728543, 0.2296681384418174),
    ("Llama 3.2 1B", "spinquant+sparsegpt 2:4+w4", 121.73500664417604, 0.27853017327225654, 0.22952570858852014),
]

MODEL_COLORS = {
    "Llama 3.1 8B": "#EFF6FF",
    "Llama 3.2 3B": "#F0FDF4",
    "Llama 3.2 1B": "#FFF7ED",
}

HEADERS = ["Model", "Config", "PPL ↓", "Hella ↑", "MMLU ↑"]
COL_WIDTHS = [1.8, 3.4, 1.4, 1.4, 1.4]
COL_ALIGN = ["left", "left", "right", "right", "right"]

ROW_HEIGHT = 0.42
HEADER_HEIGHT = 0.56
TITLE_HEIGHT = 0.62


def fmt_ppl(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 100_000:
        return f"{value / 1000:.0f}k"
    if value >= 10_000:
        return f"{value / 1000:.1f}k"
    if value >= 1000:
        return f"{value:.0f}"
    if value >= 100:
        return f"{value:.1f}"
    return f"{value:.2f}"


def fmt_score(value: float) -> str:
    return f"{value * 100:.1f}%"


def main() -> None:
    total_width = sum(COL_WIDTHS) + 0.4
    fig_height = TITLE_HEIGHT + HEADER_HEIGHT + len(ROWS) * ROW_HEIGHT + 0.3

    fig, ax = plt.subplots(figsize=(total_width, fig_height))
    ax.set_xlim(0, total_width)
    ax.set_ylim(0, fig_height)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    col_x = [0.2]
    for width in COL_WIDTHS[:-1]:
        col_x.append(col_x[-1] + width)

    y_top = fig_height - TITLE_HEIGHT

    header_bg = "#1E293B"
    rect = mpatches.FancyBboxPatch(
        (0.1, y_top - HEADER_HEIGHT),
        total_width - 0.2,
        HEADER_HEIGHT,
        boxstyle="round,pad=0.02",
        facecolor=header_bg,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(rect)

    for i, (header, x, width) in enumerate(zip(HEADERS, col_x, COL_WIDTHS)):
        ha = "right" if COL_ALIGN[i] == "right" else "left"
        xpos = x + width - 0.12 if ha == "right" else x + 0.12
        ax.text(
            xpos,
            y_top - HEADER_HEIGHT / 2,
            header,
            ha=ha,
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="white",
            zorder=3,
        )

    prev_model = None
    for row_idx, (model, config, ppl, hella, mmlu) in enumerate(ROWS):
        y = y_top - HEADER_HEIGHT - (row_idx + 1) * ROW_HEIGHT
        bg = MODEL_COLORS[model]
        rect = mpatches.FancyBboxPatch(
            (0.1, y),
            total_width - 0.2,
            ROW_HEIGHT,
            boxstyle="square,pad=0",
            facecolor=bg,
            edgecolor="#E2E8F0",
            linewidth=0.5,
            zorder=1,
        )
        ax.add_patch(rect)

        show_model = model != prev_model
        values = [
            model if show_model else "",
            config,
            fmt_ppl(ppl),
            fmt_score(hella),
            fmt_score(mmlu),
        ]

        for i, (value, x, width) in enumerate(zip(values, col_x, COL_WIDTHS)):
            ha = "right" if COL_ALIGN[i] == "right" else "left"
            xpos = x + width - 0.12 if ha == "right" else x + 0.12
            ax.text(
                xpos,
                y + ROW_HEIGHT / 2,
                value,
                ha=ha,
                va="center",
                fontsize=9.4,
                fontweight="bold" if (i == 0 and show_model) else "normal",
                color="#0F172A",
                zorder=3,
            )

        if show_model and row_idx > 0:
            ax.plot(
                [0.1, total_width - 0.1],
                [y + ROW_HEIGHT, y + ROW_HEIGHT],
                color="#94A3B8",
                linewidth=1.0,
                zorder=4,
            )

        prev_model = model

    ax.text(
        total_width / 2,
        fig_height - 0.12,
        "MLX.Sparse — Nightly Results",
        ha="center",
        va="top",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )

    out = Path("tmp/mlx_sparse_nightly_results.png")
    plt.tight_layout(pad=0)
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    print(out.resolve())


if __name__ == "__main__":
    main()
