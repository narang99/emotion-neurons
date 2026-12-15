import base64
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = json.load(open("numbers.json"))
V = np.load("vectors.npz")
neurons = N["neurons"]
GROUPS = ["common", "replaced", "new"]
COL = {"intact": "#4c78a8", "pruned": "#e8833a"}
plt.rcParams.update({"font.size": 11, "figure.facecolor": "white"})


def img(v):
    return np.asarray(v).reshape(64, 64)


def fig_coefs():
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x, pos, labels = 0.0, [], []
    bounds = []
    for g in GROUPS:
        start = x
        for i, n in enumerate(neurons):
            if n["group"] != g:
                continue
            ax.bar(x - 0.2, n["coef_intact"], 0.4, color=COL["intact"], label="intact" if not pos else None)
            ax.bar(x + 0.2, n["coef_50"], 0.4, color=COL["pruned"], label="pruned 50%" if not pos else None)
            for dx, k in ((-0.2, "coef_intact"), (0.2, "coef_50")):
                v = n[k]
                ax.text(
                    x + dx * 1.3,
                    v + (0.2 if v >= 0 else -0.2),
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=8,
                )
            pos.append(x)
            labels.append(n["name"])
            x += 1
        bounds.append((start - 0.5, x - 0.5, g))
        x += 0.7
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(-9.5, 9)
    ax.set_ylabel("coefficient (harmful minus harmless activation)")
    for a, b, g in bounds:
        ax.text((a + b) / 2, 8.3, g, ha="center", fontsize=12, weight="bold")
        ax.axvspan(a, b, color="#f2f2f2" if g != "replaced" else "#fafafa", zorder=0)
    ax.legend(loc="lower right")
    ax.set_title("Coefficient of each neuron, intact vs pruned")
    fig.tight_layout()
    fig.savefig("fig_A_coefficients.png", dpi=130)
    plt.close(fig)


def fig_columns():
    allv = np.concatenate([V["columns_intact"].ravel(), V["columns_50"].ravel()])
    lim = float(np.percentile(np.abs(allv), 99.5))
    for g in GROUPS:
        idx = [i for i, n in enumerate(neurons) if n["group"] == g]
        nr = len(idx)
        fig = plt.figure(figsize=(11, 3.7 * nr))
        gs = fig.add_gridspec(nr, 4, width_ratios=[1, 1, 1, 0.05], hspace=0.3, wspace=0.08)
        axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(nr)])
        for r, i in enumerate(idx):
            n = neurons[i]
            a, b = V["columns_intact"][i], V["columns_50"][i]
            for c, (v, t) in enumerate(((a, "intact"), (b, "pruned 50%"), (a - b, "removed (intact - pruned)"))):
                ax = axes[r, c]
                im = ax.imshow(img(v), cmap="RdBu_r", vmin=-lim, vmax=lim)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(t, fontsize=10)
                if c == 0:
                    ax.set_ylabel(
                        f"{n['name']}\n{n['zeroed_percent_50']}% zeroed\ncosine {n['column_cosine_50']}",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=10,
                        fontsize=10,
                    )
        fig.colorbar(im, cax=fig.add_subplot(gs[:, 3]), label="value")
        fig.suptitle(f"Output columns: {g} (colour limit +/-{lim:.3f}, same for every image)", y=1 - 0.2 / (3.7 * nr))
        fig.subplots_adjust(left=0.2, right=0.93, top=1 - 0.7 / (3.7 * nr), bottom=0.03)
        fig.savefig(f"fig_B_columns_{g}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    return lim


def fig_sums():
    names = ["common", "replaced", "new", "intact_top10"]
    fig = plt.figure(figsize=(18, 16))
    gs = fig.add_gridspec(4, 6, width_ratios=[1, 1, 1, 0.05, 0.28, 1.1], hspace=0.25, wspace=0.2)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in (0, 1, 2, 5)] for r in range(4)])
    for r, g in enumerate(names):
        a, b = V[f"sum_{g}_intact"], V[f"sum_{g}_s50"]
        gd = N["groups"][g]
        lim = float(np.percentile(np.abs(np.concatenate([a, b])), 99.5))
        for c, (v, t) in enumerate(((a, "intact"), (b, "pruned 50%"), (b - a, "pruned minus intact"))):
            ax = axes[r, c]
            im = ax.imshow(img(v), cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(t)
            if c == 0:
                ax.set_ylabel(
                    f"{g}\ncosine {gd['cosine_50']}\nlength {gd['length_intact']} to {gd['length_50']}",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12,
                )
        fig.colorbar(im, cax=fig.add_subplot(gs[r, 3]), label="value")
        ax = axes[r, 3]
        ax.scatter(a, b, s=3, alpha=0.4, color="#4c78a8")
        m = float(np.percentile(np.abs(np.concatenate([a, b])), 99.9)) * 1.1
        ax.plot([-m, m], [-m, m], "k--", lw=1, label="y = x")
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
        ax.set_aspect("equal")
        ax.set_xlabel("intact value")
        ax.set_ylabel("pruned value")
        ax.set_title(f"4096 dimensions (cosine {gd['cosine_50']})")
        ax.legend(loc="upper left")
    fig.suptitle("Summed write of each group (colour limit per row, shared by the three images)", y=0.995, fontsize=14)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.95, bottom=0.03)
    fig.savefig("fig_C_sums.png", dpi=95, bbox_inches="tight")
    plt.close(fig)


def b64(p):
    return base64.b64encode(open(p, "rb").read()).decode()


def html(lim):
    G = N["groups"]
    B = N["between_groups"]
    z = [n["zeroed_percent_50"] for n in neurons]
    cs = [n["column_cosine_50"] for n in neurons]
    c, r, nw = G["common"], G["replaced"], G["new"]

    def im(p, cap):
        return f'<figure><img src="data:image/png;base64,{b64(p)}"><figcaption>{cap}</figcaption></figure>'

    body = f"""
<h1>How the refusal neurons of Qwen3-8B change under 50% Wanda pruning</h1>
<div class="answer"><p>The summed write of the common neurons barely turns: cosine {c["cosine_50"]} with the intact sum.</p>
<p>It gets shorter, from {c["length_intact"]} to {c["length_50"]}, mostly because the coefficients shrink.</p>
<p>The columns are changed too, but only a little. The replaced and new groups each keep their own direction, and they are different directions.</p></div>

<h2>1. The common neurons and their sum</h2>
<p>These 7 neurons are in the top 10 of both models.</p>
{im("fig_C_sums.png", "Figure C. Summed write per group as 64x64 images, with intact against pruned in a scatter on the right.")}
<ul>
<li>Sum of the common group: cosine {c["cosine_50"]}, length {c["length_intact"]} to {c["length_50"]}.</li>
<li>Changing only the coefficients: cosine {c["only_coefs_change"]["cosine"]}, length {c["only_coefs_change"]["length"]}.</li>
<li>Changing only the columns: cosine {c["only_columns_change"]["cosine"]}, length {c["only_columns_change"]["length"]}.</li>
<li>So the direction change comes about equally from both. The shrinking comes mostly from the coefficients.</li>
<li>The 64x64 images look like noise. That is expected: a pixel's position has no meaning, because residual dimensions have no order. Compare the scatter: points near the y = x line mean the same value in both models.</li>
<li>The flat strip at pruned = 0 is where Wanda zeroed that dimension in every column of the group. It happens on 531 of the 4096 dimensions for the replaced group and 509 for the new one, and only 16 for the larger common group. The intact values there are small.</li>
</ul>

<h2>2. The coefficients</h2>
{im("fig_A_coefficients.png", "Figure A. Coefficient of each neuron, intact and pruned. The sign only says which way the neuron fires.")}
<ul>
<li>Coefficient: mean activation on harmful prompts minus on harmless prompts.</li>
<li>All 3 replaced neurons shrink in size ({", ".join(str(abs(n["coef_intact"])) + " to " + str(abs(n["coef_50"])) for n in neurons if n["group"] == "replaced")}).</li>
<li>All 3 new neurons grow ({", ".join(str(n["coef_intact"]) + " to " + str(n["coef_50"]) for n in neurons if n["group"] == "new")}).</li>
<li>In the common group, {neurons[0]["name"]} falls from {abs(neurons[0]["coef_intact"])} to {abs(neurons[0]["coef_50"])} in size, and {neurons[5]["name"]} falls from {neurons[5]["coef_intact"]} to {neurons[5]["coef_50"]}. {neurons[1]["name"]} grows from {abs(neurons[1]["coef_intact"])} to {abs(neurons[1]["coef_50"])} in size.</li>
</ul>

<h2>3. The output columns</h2>
<ul>
<li>Wanda zeroes {min(z)}% to {max(z)}% of each column's numbers, but mostly small ones.</li>
<li>So each column keeps a cosine of {min(cs)} to {max(cs)} with its intact version.</li>
<li>The "removed" image is the intact column minus the pruned one. It is much fainter than the columns themselves.</li>
<li>Colour limit is +/-{lim:.3f} for every image (99.5th percentile of the absolute values), so single huge dimensions are clipped.</li>
<li>Pixel positions have no meaning here either.</li>
</ul>
{im("fig_B_columns_common.png", "Figure B. Common neurons: intact, pruned, and what was removed.")}
{im("fig_B_columns_replaced.png", "Figure B. Replaced neurons.")}
{im("fig_B_columns_new.png", "Figure B. New neurons.")}

<h2>4. The replaced and new groups</h2>
<ul>
<li>Replaced (3 neurons that left the top 10): sum cosine {r["cosine_50"]}, length {r["length_intact"]} to {r["length_50"]}.</li>
<li>New (3 neurons that entered it): sum cosine {nw["cosine_50"]}, length {nw["length_intact"]} to {nw["length_50"]}.</li>
<li>Each group keeps its own direction. They do not write the same direction as each other: cosine {B["replaced_vs_new_intact"]} in the intact model.</li>
<li>The full intact top 10 against the full pruned top 10: cosine {B["intact_top10_vs_pruned_top10"]}.</li>
<li>Not claimed: that neurons inside a group point the same way (only their sum is stable), that the new neurons compensate for the others, or that this causes the drop in refusal. These are still being tested.</li>
</ul>
"""
    css = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#fafaf7;color:#222;max-width:1100px;margin:30px auto;padding:0 20px;line-height:1.5}
h1{font-size:26px}h2{margin-top:40px;border-bottom:1px solid #ddd;padding-bottom:4px}
.answer{background:#fff;border-left:4px solid #4c78a8;padding:6px 18px;font-size:17px}
figure{margin:18px 0;text-align:center}img{max-width:100%;border:1px solid #ddd;background:#fff}
figcaption{font-size:13px;color:#555}li{margin:4px 0}"""
    open("report.html", "w").write(
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Refusal neurons under Wanda 50%</title><style>{css}</style></head><body>{body}</body></html>"
    )


fig_coefs()
lim = fig_columns()
fig_sums()
html(lim)
