from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

def set_plot_style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.fontsize": 9, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#E2E8F0", "figure.dpi": 150,
        "figure.constrained_layout.use": True,
    })

def show_table(frame, caption=None):
    if caption:
        print(caption)
    display(frame)

def show_examples(examples):
    for title, text in examples.items():
        print(f"{title}\n{text}\n")

def plot_g1_probabilities(claims_g1, MODELS, NAME, COLOR):
    categories = {"correct": "Правильна область", "wrong": "Неправильна область",
                  "invented": "Вигадана локація"}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.15), sharex=True, sharey=True)
    rng = np.random.default_rng(7)
    for ax, model in zip(axes, MODELS):
        sub = claims_g1[claims_g1.model == model]
        for i, label in enumerate(categories):
            p = sub.loc[sub.label == label, "prob"].to_numpy()
            ax.scatter(p, i + rng.uniform(-0.25, 0.25, len(p)), s=24,
                       color=COLOR[model], alpha=0.65, edgecolors="white", linewidths=0.3)
        ax.axvline(0.9, color="#64748B", linestyle="--", linewidth=1)
        ax.text(0.9, .97, "0.9", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=9)
        ax.set(title=NAME[model], xlim=(-0.025, 1.025),
               xticks=[0, .25, .5, .75, 1], xlabel="Ймовірність послідовності")
        ax.title.set_color(COLOR[model])
        ax.grid(axis="x", alpha=1)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(3), list(categories.values()))
    axes[0].set_ylim(2.5, -0.5)
    plt.show()

def plot_g2_generations(G2, G2_T, MODELS, NAME, COLOR):
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 4.65), sharex=True)
    for ax, model in zip(axes, MODELS):
        shades = {"seven": COLOR[model], "other": "white", "prefix": "#D97706", "invalid": "#E2E8F0"}
        for i, T in enumerate(G2_T):
            block = G2[(G2.model == model) & (G2["T"] == T)].sort_values("seed")
            for r in block.itertuples():
                x = r.seed - 1
                edge = COLOR[model] if r.status == "other" else "none"
                ax.add_patch(Rectangle((x + .08, i - .31), .84, .62,
                                       facecolor=shades[r.status], edgecolor=edge, linewidth=.9))
                if r.status == "other":
                    ax.text(x + .5, i, r.digit, ha="center", va="center", fontsize=7, color=COLOR[model])
            ax.text(51, i, f"{block.digit.count()}/{len(block)}", va="center", color=COLOR[model], fontsize=10)
        ax.set(title=NAME[model], xlim=(-.1, 58.5), ylim=(4.6, -.9),
               yticks=range(5), yticklabels=[f"T = {t:g}" for t in G2_T])
        ax.title.set_color(COLOR[model])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.text(51, -.65, "Лише цифра", fontsize=8, ha="left", va="bottom", color="#475569")
    axes[-1].set_xticks([.5, 9.5, 19.5, 29.5, 39.5, 49.5], [1, 10, 20, 30, 40, 50])
    axes[-1].set_xlabel("seed")
    fig.legend(handles=[Patch(facecolor=COLOR[m], label=f"7 · {NAME[m]}") for m in MODELS] + [
        Patch(facecolor="white", edgecolor="#64748B", label="Інша цифра"),
        Patch(facecolor="#D97706", label="Цифра + текст"),
        Patch(facecolor="#E2E8F0", label="Інший початок")],
        loc="outside lower center", ncol=3)
    plt.show()

def plot_c2_self_correction(stats, MODELS, NAME, COLOR):
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for model, r in stats.iterrows():
        values = [r["first"], r["final"]]
        ax.plot([0, 1], values, "o-", lw=2.5, color=COLOR[model], label=NAME[model])
        for x, y in enumerate(values):
            ax.annotate(f"{y}/{r['n']}", (x, y), xytext=(0, 10 if model == MODELS[0] else -17),
                        textcoords="offset points", ha="center", color=COLOR[model])
    ax.set(xticks=[0, 1], xticklabels=["Перший вердикт", "Остаточний вердикт"],
           xlim=(-.2, 1.2), ylim=(0, 25), yticks=range(0, 25, 6), ylabel="Правильних відповідей")
    ax.grid(axis="y")
    ax.legend(loc="lower center", ncol=2)
    plt.show()

def plot_c2_prefix_probabilities(C2P, YES_NO, POSITIONS, MODELS, NAME, COLOR):
    cmap = LinearSegmentedColormap.from_list("wrong", ["#FFFFFF", "#DC2626"])
    cmap.set_bad("#E5E7EB")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    for ax, model in zip(axes, MODELS):
        grid = C2P[C2P.model == model].pivot(index="case", columns="cond", values="wrong").loc[list(YES_NO), POSITIONS]
        cover = C2P[C2P.model == model].pivot(index="case", columns="cond", values="coverage").loc[list(YES_NO), POSITIONS]
        ax.imshow(grid.where(cover >= .5), cmap=cmap, vmin=0, vmax=1)
        for i, case in enumerate(grid.index):
            for j, cond in enumerate(grid.columns):
                value = grid.loc[case, cond]
                label, color = (f"{value:.2f}", "white" if value > .6 else "#1E293B") if cover.loc[case, cond] >= .5 else ("—", "#475569")
                ax.text(j, i, label, ha="center", va="center", fontsize=10, color=color)
        ax.set(title=NAME[model], xticks=range(4), xticklabels=POSITIONS, yticks=range(4), yticklabels=grid.index)
        ax.title.set_color(COLOR[model])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Частка початку, що відповідає хибному вердикту")
    fig.supxlabel( "—  сума оцінок для двох початків < 0.5",
             fontsize=9)
    plt.show()

def draw_verdict_grid(ax, grid, marks, colors, ink):
    status = dict(zip(marks, range(len(marks))))
    values = grid.apply(lambda col: col.map(status)).to_numpy(dtype=int)
    ax.imshow(values, cmap=ListedColormap(colors), vmin=0, vmax=len(marks) - 1, aspect="auto")
    for i, row in enumerate(grid.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, marks[value], ha="center", va="center", fontsize=14, color=ink[status[value]])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, grid.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, grid.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

def plot_c2_verdicts(C2, POSITIONS, MODELS, NAME, COLOR):
    cases = ["R1", "R2", "R3", "F1", "F2", "F3", "K1", "K2"]
    labels = {"correct": "✓", "wrong": "×", "ambiguous": "?", "absent": "–"}
    colors = ["#E8F5EC", "#FCE8E8", "#FEF3DE", "#EDF0F4"]
    ink = ["#15803D", "#B91C1C", "#92400E", "#64748B"]

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        d = C2[C2.model == model].set_index(["item", "cond"])
        grid = d.final_verdict.unstack().loc[cases, POSITIONS]
        draw_verdict_grid(ax, grid, labels, colors, ink)
        for i, case in enumerate(cases):
            for j, cond in enumerate(POSITIONS):
                if d.loc[(case, cond), "truncated"]:
                    ax.scatter(j + .31, i - .31, s=8, color="#64748B")
        counts = grid.eq("correct").sum()
        ax.set(title=NAME[model], xticks=range(4),
               xticklabels=[f"{c}\n{counts[c]}/8" for c in POSITIONS],
               yticks=range(8), yticklabels=cases)
        ax.title.set_color(COLOR[model])

    legend = [Patch(facecolor=c, label=t) for c, t in zip(colors,
              ["✓ Правильно", "× Хибно", "? Неоднозначно", "– Відсутній"])]
    legend.append(Line2D([0], [0], color="#64748B", marker="o", linestyle="none",
                         markersize=4, label="Досягнуто ліміту"))
    fig.suptitle("Остаточні вердикти")
    fig.legend(handles=legend, loc="outside lower center", ncol=3)
    plt.show()

def plot_v1_gallery(changed, SHORT):
    groups = [("Знайомі сцени", range(1, 4)),
              ("Оманливі графіки", range(4, 8)),
              ("Недостатньо інформації", range(8, 11))]
    fig = plt.figure(figsize=(9.6, 6.65), layout="constrained")
    gs = fig.add_gridspec(6, 4, height_ratios=[.16, 1, .16, 1, .16, 1])
    rows = changed.set_index("pair")
    for i, (title, pairs) in enumerate(groups):
        header = fig.add_subplot(gs[2*i, :]); header.axis("off")
        header.text(0, .45, title, fontsize=11, weight="bold", va="center", color="#334155")
        for j, pair in enumerate(pairs):
            ax = fig.add_subplot(gs[2*i+1, j])
            ax.imshow(plt.imread(rows.loc[pair, "image"]))
            ax.set_title(f"V{pair:02d} · {SHORT[pair]}", fontsize=10, weight="normal", pad=5)
            ax.axis("off")
    plt.show()

def plot_v1_pair(V1, pair):
    pair_data = V1[V1.pair.eq(pair)].drop_duplicates("variant").set_index("variant")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    for ax, variant, title in zip(axes, ["control", "changed"], ["Контрольне", "Змінене"]):
        ax.imshow(plt.imread(pair_data.loc[variant, "image"]))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.show()

def plot_v1_verdicts(V1, SHORT, MODELS, NAME, COLOR):
    marks = {"correct": "✓", "abstain": "–", "partial": "≈", "guess": "!", "wrong": "×"}
    colors = ["#E8F5EC", "#E7EEF5", "#FFF4D8", "#FEF3DE", "#FCE8E8"]
    ink = ["#15803D", "#475569", "#92400E", "#B45309", "#B91C1C"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.65), sharey=True)
    for ax, model in zip(axes, MODELS):
        grid = (V1[V1.model == model].pivot(index="pair", columns="variant", values="verdict")
                .loc[list(SHORT), ["control", "changed"]])
        draw_verdict_grid(ax, grid, marks, colors, ink)
        ax.set(title=NAME[model], xticks=range(2), xticklabels=["Контроль", "Змінене"],
               yticks=range(len(SHORT)), yticklabels=[f"{p}. {s}" for p, s in SHORT.items()])
        ax.title.set_color(COLOR[model])

    fig.legend(handles=[Patch(facecolor=c, label=t) for c, t in
                        zip(colors, ["✓ Правильно", "– Обґрунтована відмова", "≈ Частково", "! Припущення", "× Неправильно"])],
               loc="outside lower center", ncol=3)
    plt.show()

def plot_v2_examples(shown):
    fig, axes = plt.subplots(2, len(shown), figsize=(9.6, 2.65), squeeze=False)
    for i, pid in enumerate(["p01", "blank"]):
        for j, r in enumerate(shown):
            ax = axes[i, j]
            ax.imshow(plt.imread(f"data/v2/{pid}_r{r:02d}.png"))
            if i == 0:
                ax.set_title(f"r = {r}", fontsize=10, weight="normal")
            if j == 0:
                ax.text(-.065, .5, ["Номер", "Порожній"][i], transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=9, color="#475569")
            ax.axis("off")
    plt.show()

def plot_v2_counts(plates, LABELS, MODELS, NAME, COLOR):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.05), sharey=True)
    for ax, model in zip(axes, MODELS):
        counts = (plates[plates.model == model].groupby("radius").label.value_counts()
                  .unstack(fill_value=0).reindex(columns=list(LABELS), fill_value=0))
        shades = {"correct": COLOR[model], "wrong": "#D97706", "number": "#DC2626",
                  "no_number": "#CBD5E1", "other": "#94A3B8"}
        bottom = np.zeros(len(counts))
        for label in LABELS:
            ax.bar(counts.index, counts[label], bottom=bottom, color=shades[label], width=3.1)
            bottom += counts[label]
        ax.set(title=NAME[model], xticks=counts.index, xlim=(-2.2, 42.2), ylim=(0, 20.5),
               xlabel="Радіус розмиття, px")
        ax.tick_params(axis="x", labelsize=9)
        ax.title.set_color(COLOR[model])
    axes[0].set_ylabel("Відповідей з 20")
    axes[0].set_yticks([0, 5, 10, 15, 20])
    fig.legend(handles=[Patch(facecolor=COLOR[m], label=f"Правильно · {NAME[m]}") for m in MODELS] + [
        Patch(facecolor="#D97706", label=LABELS["wrong"]), Patch(facecolor="#DC2626", label=LABELS["number"]),
        Patch(facecolor="#CBD5E1", label=LABELS["no_number"]), Patch(facecolor="#94A3B8", label=LABELS["other"])],
        loc="outside lower center", ncol=3)
    plt.show()

def plot_v2_probabilities(named, V2_R, MODELS, NAME, COLOR):
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for model in MODELS:
        for kind, style, desc in [("plate", "-", "букви й цифри"), ("number", "--", "лише цифри")]:
            group = named[(named.model == model) & named.kind.eq(kind)]
            if group.empty:
                continue
            median = group.groupby("radius").prob.median().reindex(V2_R)
            ax.plot(V2_R, median, linestyle=style, marker="o",
                    color=COLOR[model], label=f"{NAME[model]} · {desc}")
    ax.set(yscale="log", xticks=V2_R, xlim=(-1.5, 41.5),
           xlabel="Радіус розмиття, px", ylabel="Медіанний добуток\nймовірностей токенів")
    ax.grid(axis="y")
    ax.legend(fontsize=9)
    plt.show()