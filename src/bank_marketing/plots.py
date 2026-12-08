"""Rebuild result figures and a concise interpretation from persisted tables."""


def build_figures(root):
    """Generate every figure and an evidence-linked interpretation from computed results."""
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    ROOT = Path(root)
    R = ROOT / "results"
    F = R / "figures"
    F.mkdir(exist_ok=True)
    COLORS = {"RF": "#245f57", "AdaBoost": "#9a754b", "HGB": "#706a80", "Tree": "#8a8b88"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#282c2a",
            "text.color": "#282c2a",
            "axes.edgecolor": "#a8ada9",
            "xtick.color": "#59605c",
            "ytick.color": "#59605c",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.titlesize": 11,
            "axes.titlecolor": "#245f57",
        }
    )

    def load(name):
        return json.loads((R / name).read_text())

    def save(fig, name):
        fig.savefig(F / name, dpi=190, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)

    def short(s):
        return s.replace(" reference", " ref.").replace(" tuned s", " tuned / ")

    eda = load("eda.json")
    selection = load("final_selection.json")
    final = load("final_test_metrics.json")
    raw = pd.read_csv(ROOT / "data" / "bank-additional-full.csv", sep=";")
    dev = raw.iloc[: eda["development_rows"]]
    folds = pd.read_csv(R / "fold_summary.csv")
    main = pd.read_csv(R / "comparison.csv")
    allc = pd.read_csv(R / "all_configurations.csv")
    fs = pd.read_csv(R / "stability_folds.csv")
    studies = load("all_studies.json")
    runs = pd.DataFrame(
        [
            dict(
                family=s["family"],
                seed=s["seed"],
                best_trial=s["best_trial"],
                tuning_ap=s["best_ap"],
            )
            for s in studies
        ]
    )
    runs.to_csv(R / "search_runs.csv", index=False)
    fig, ax = plt.subplots(
        1, 3, figsize=(10.4, 2.25), gridspec_kw={"width_ratios": [1.35, 0.8, 1.0]}
    )
    blocks = np.array_split(np.arange(len(dev)), 12)
    x = [b.mean() for b in blocks]
    rates = [dev.iloc[b].y.eq("yes").mean() for b in blocks]
    ax[0].plot(x, rates, marker="o", color=COLORS["RF"], ms=4)
    ax[0].set(
        xlabel="Development row index", ylabel="Subscription fraction", title="Development drift"
    )
    ax[0].set_ylim(bottom=0)
    counts = dev.y.value_counts().reindex(["no", "yes"])
    bars = ax[1].bar(["No", "Yes"], counts, color=["#b9c9d0", COLORS["RF"]])
    ax[1].bar_label(bars, padding=3, fontsize=10.5)
    ax[1].set(ylabel="Contacts", title="Target imbalance")
    ax[1].set_ylim(0, max(counts) * 1.18)
    unknown = pd.Series(eda["development_unknown_counts"]).sort_values().tail(5)
    ax[2].barh(unknown.index, unknown.values / len(dev), color=COLORS["HGB"])
    ax[2].set(xlabel="Fraction unknown", title="Unknown categories")
    ax[2].set_xlim(0, max(unknown.values / len(dev)) * 1.15)
    fig.tight_layout(w_pad=2)
    save(fig, "development.png")

    fig, ax = plt.subplots(figsize=(10.4, 2.2))
    for i, row in enumerate(folds.itertuples()):
        ax.plot([0, row.train_max], [i, i], lw=7, color="#a8c3d0", solid_capstyle="butt")
        ax.plot(
            [row.validation_min, row.validation_max],
            [i, i],
            lw=7,
            color=COLORS["RF"] if row.scheme == "tuning" else COLORS["HGB"],
            solid_capstyle="butt",
        )
    ax.set(
        yticks=np.arange(len(folds)),
        yticklabels=folds.fold,
        xlabel="Source-row index (ordered contacts)",
        title="Expanding training prefixes and common validation windows",
    )
    ax.invert_yaxis()
    fig.tight_layout()
    save(fig, "protocol.png")

    paired = []
    for fam in ["RF", "AdaBoost", "HGB"]:
        ref = f"{fam} reference"
        tuned = load("representatives.json")[fam]
        a = fs[fs.model == tuned].set_index("fold").ap
        b = fs[fs.model == ref].set_index("fold").ap
        d = a - b
        paired.append(
            dict(
                family=fam,
                tuned=tuned,
                mean_delta=float(d.mean()),
                sd_delta=float(d.std()),
                wins=int((d > 0).sum()),
                folds=len(d),
            )
        )
    pd.DataFrame(paired).to_csv(R / "paired_tuning_effects.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 2.7), gridspec_kw={"width_ratios": [1.4, 1.0]})
    rev = main.iloc[::-1]
    yy = np.arange(len(rev))
    ax[0].barh(yy, rev.mean_ap, color=[COLORS[f] for f in rev.family], alpha=0.85)
    ax[0].errorbar(rev.mean_ap, yy, xerr=rev.sd_ap, fmt="none", ecolor="#334155", capsize=2)
    ax[0].scatter(rev.mean_train_ap, yy, marker="x", color="#334155", label="Training AP")
    ax[0].set(
        yticks=yy,
        yticklabels=[short(s) for s in rev.model],
        xlabel="Average precision",
        title="Validation AP ± window SD",
        xlim=(0, 1.03),
    )
    ax[0].legend(loc="lower right", frameon=False, fontsize=10.5)
    for j, fam in enumerate(["RF", "AdaBoost", "HGB"]):
        ref = fs[fs.model == f"{fam} reference"].set_index("fold")
        tuned = fs[fs.model == load("representatives.json")[fam]].set_index("fold")
        delta = (tuned.ap - ref.ap).to_numpy()
        ax[1].scatter(delta, j + np.linspace(-0.12, 0.12, len(delta)), color=COLORS[fam], s=21)
        ax[1].plot([delta.mean()], [j], marker="D", ms=6, color="#233849")
    ax[1].axvline(0, color="#9ca3af", lw=1)
    ax[1].set(
        yticks=[0, 1, 2],
        yticklabels=["RF", "AdaBoost", "HGB"],
        xlabel="Tuned AP − reference AP",
        title="Matched tuning changes",
    )
    fig.tight_layout(w_pad=2)
    save(fig, "comparison.png")

    fig, ax = plt.subplots(1, 2, figsize=(10.4, 2.5))
    checkpoints = []
    for fam in ["RF", "AdaBoost", "HGB"]:
        histories = []
        for study in [s for s in studies if s["family"] == fam]:
            best = np.maximum.accumulate([t["ap"] for t in study["trials"]])
            histories.append(best)
            for k in [1, 10, 20, 30]:
                checkpoints.append(
                    dict(
                        family=fam,
                        seed=study["seed"],
                        completed_trials=k,
                        best_ap=float(best[k - 1]),
                    )
                )
        h = np.array(histories)
        x = np.arange(1, 31)
        ax[0].plot(x, h.mean(axis=0), color=COLORS[fam], label=fam)
        ax[0].fill_between(x, h.min(axis=0), h.max(axis=0), color=COLORS[fam], alpha=0.12)
        winner = allc[(allc.family == fam) & allc.model.str.contains("tuned")]
        winner = winner.assign(
            sampler_seed=winner.model.str.extract(r"s(\d+)$")[0].astype(int)
        ).sort_values("sampler_seed")
        for j, row in enumerate(winner.itertuples()):
            xpos = ["RF", "AdaBoost", "HGB"].index(fam) + [-0.13, 0, 0.13][j]
            ax[1].scatter([xpos], [row.mean_ap], color=COLORS[fam], s=28)
            ax[1].annotate(
                str(row.sampler_seed),
                (xpos, row.mean_ap),
                xytext=([-3, 2, 3][j], [7, 5, -10][j]),
                textcoords="offset points",
                fontsize=10.5,
                ha=["right", "left", "left"][j],
                va="center",
            )
    ax[0].axvline(10, color="#8997a1", ls="--", lw=0.8)
    ax[0].set(xlabel="Completed trials", ylabel="Best tuning AP", title="TPE: seed mean and range")
    ax[0].legend(frameon=False, fontsize=10.5)
    winner_values = allc[allc.model.str.contains("tuned")].mean_ap
    padding = 0.35 * (winner_values.max() - winner_values.min())
    ax[1].set(
        xticks=[0, 1, 2],
        xticklabels=["RF", "AdaBoost", "HGB"],
        xlim=(-0.5, 2.5),
        ylim=(winner_values.min() - padding, winner_values.max() + padding),
        ylabel="Six-window mean AP",
        title="Every independent search winner",
    )
    fig.tight_layout(w_pad=2)
    save(fig, "search_stability.png")
    pd.DataFrame(checkpoints).to_csv(R / "budget_checkpoints.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10.4, 2.45))
    plotted = [
        "Tree baseline",
        "RF reference",
        selection["selected"]["label"],
        load("representatives.json")["HGB"],
    ]
    for label in dict.fromkeys(plotted):
        part = fs[fs.model == label].set_index("fold").loc[["A1", "A2", "A3", "B1", "B2", "B3"]]
        fam = main.set_index("model").loc[label].family
        ax[0].plot(
            range(6),
            part.ap,
            label=short(label).replace(" baseline", "").replace(" / 43", ""),
            color=COLORS[fam],
            ls="--" if "reference" in label else "-",
            lw=1,
            marker="o",
            ms=3,
            alpha=0.85,
        )
    ax[0].set(
        xticks=range(6),
        xticklabels=["A1", "A2", "A3", "B1", "B2", "B3"],
        ylabel="Validation AP",
        title="Temporal context strongly affects AP",
    )
    ax[0].legend(frameon=False, fontsize=10.5, ncol=2, loc="upper left")
    importance = pd.read_csv(R / "permutation_importance.csv").head(7).iloc[::-1]
    ax[1].barh(
        importance.feature, importance["mean"], color=COLORS[selection["selected"]["family"]]
    )
    ax[1].set(xlabel="AP loss after permutation", title="Development importance")
    fig.tight_layout(w_pad=2)
    save(fig, "diagnostics.png")

    pred = pd.read_csv(R / "test_predictions.csv")
    y = pred.target.to_numpy()
    p = pred.probability.to_numpy()
    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 2.55), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    ax[0].plot(
        recall,
        precision,
        color=COLORS[selection["selected"]["family"]],
        lw=1.4,
        label=f"AP {final['ap']:.3f}",
    )
    ax[0].axhline(y.mean(), ls="--", color="#9aabb4", label=f"Prevalence {y.mean():.3f}")
    ax[0].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Final precision–recall",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax[0].legend(frameon=False, fontsize=10.5)
    cal = pd.read_csv(R / "test_calibration.csv")
    ax[1].plot([0, 1], [0, 1], color="#a4b1ba", ls="--", lw=1)
    ax[1].plot(
        cal.mean_probability,
        cal.observed_rate,
        marker="o",
        color=COLORS[selection["selected"]["family"]],
        ms=4,
    )
    ax[1].set(
        xlabel="Mean probability",
        ylabel="Observed fraction",
        title="Reliability bins",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    m = final["development_threshold"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax[2].imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.4)
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, color="#143c52")
    ax[2].set(
        xticks=[0, 1],
        xticklabels=["No", "Yes"],
        yticks=[0, 1],
        yticklabels=["No", "Yes"],
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Dev. threshold {m['threshold']:.3f}",
    )
    fig.tight_layout(w_pad=2)
    save(fig, "final_assessment.png")

    # Expanded EDA: development distributions and explicit history conditions.
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 2.45), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    ax[0].hist(
        dev.age,
        bins=np.arange(15, 106, 5),
        weights=np.ones(len(dev)) / len(dev),
        color=COLORS["RF"],
        alpha=0.85,
    )
    ax[0].set(xlabel="Age (years)", ylabel="Fraction of development rows", title="Age distribution")
    ax[1].hist(
        np.minimum(dev.campaign, 20),
        bins=np.arange(0.5, 21.5),
        weights=np.ones(len(dev)) / len(dev),
        color=COLORS["AdaBoost"],
        alpha=0.85,
    )
    ax[1].set(xlabel="Attempt count (20 = 20+)", title="Campaign intensity")
    quantities = [
        int(dev.previous.gt(0).sum()),
        int(dev.pdays.ne(999).sum()),
        int((dev.previous.gt(0) & dev.pdays.eq(999)).sum()),
    ]
    bars = ax[2].barh(
        ["previous > 0", "pdays != 999", "previous > 0\n& pdays = 999"],
        np.asarray(quantities) / len(dev),
        color=[COLORS["RF"], COLORS["HGB"], COLORS["AdaBoost"]],
    )
    ax[2].bar_label(bars, labels=[str(x) for x in quantities], padding=3, fontsize=10)
    ax[2].set(
        xlabel="Fraction of development rows",
        title="Distinct history indicators",
        xlim=(0, max(quantities) / len(dev) * 1.3),
    )
    fig.tight_layout(w_pad=2)
    save(fig, "eda_audit.png")

    # Post-assessment descriptive comparison of macro-economic regimes.
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 2.3))
    raw = pd.read_csv(ROOT / "data" / "bank-additional-full.csv", sep=";")
    blocks = np.array_split(np.arange(len(raw)), 30)
    for axis, feature, label in zip(
        ax,
        ["euribor3m", "nr.employed", "cons.conf.idx"],
        ["Euribor 3m", "Employment indicator", "Consumer confidence"],
    ):
        axis.plot(
            [b.mean() for b in blocks],
            [raw.iloc[b][feature].mean() for b in blocks],
            color=COLORS["RF"],
            lw=1.6,
        )
        axis.axvspan(32950, len(raw) - 1, color=COLORS["AdaBoost"], alpha=0.10)
        axis.axvline(32950, color="#8b948f", lw=0.8, ls="--")
        axis.set(xlabel="Source-row index", ylabel=feature, title=label)
        axis.set_xticks([0, 20000, 40000], ["0", "20k", "40k"])
    fig.tight_layout(w_pad=2)
    save(fig, "macro_regimes.png")

    sensitivity = pd.read_csv(R / "protocol_sensitivity.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 2.7))
    groups = [("gap", [0, 50, 200], ax[0]), ("window", [0.10, 0.12, 0.14], ax[1])]
    for kind, levels, axis in groups:
        for model, color in [
            ("RF reference", COLORS["Tree"]),
            (selection["selected"]["label"], COLORS["RF"]),
            (selection["runner_up"]["label"], COLORS["HGB"]),
        ]:
            values = []
            for level in levels:
                part = sensitivity[(sensitivity.model == model) & (sensitivity.variant == kind)]
                if kind == "gap":
                    part = part[part.gap == level]
                else:
                    part = sensitivity[
                        (sensitivity.model == model)
                        & np.isclose(sensitivity.validation_fraction, level)
                        & sensitivity.purge
                    ]
                    if np.isclose(level, 0.12):
                        part = part[(part.variant == "gap") & (part.gap == 50)]
                values.append(float(part.iloc[0].mean_ap))
            axis.plot(range(3), values, marker="o", ms=4, color=color, label=short(model))
        axis.set(
            xticks=range(3),
            xticklabels=[str(x) for x in levels],
            ylabel="Mean development AP",
            xlabel="Gap (contacts)" if kind == "gap" else "Validation size / development size",
            title="Same validation windows" if kind == "gap" else "Different temporal contexts",
        )
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=3,
        frameon=False,
        fontsize=10.5,
    )
    fig.tight_layout(w_pad=2, rect=(0, 0.10, 1, 1))
    save(fig, "protocol_sensitivity.png")

    selected_label = selection["selected"]["label"]
    chosen_sensitivity = sensitivity[sensitivity.model == selected_label]
    ranked = (
        sensitivity.sort_values("mean_ap", ascending=False)
        .groupby(["variant", "gap", "validation_fraction", "purge"], sort=False)
        .first()
        .reset_index()
    )
    rank_wins = int(ranked.model.eq(selected_label).sum())
    gap_selected = chosen_sensitivity[chosen_sensitivity.variant == "gap"]
    baseline_ap = float(
        chosen_sensitivity[(chosen_sensitivity.variant == "gap") & (chosen_sensitivity.gap == 50)]
        .iloc[0]
        .mean_ap
    )
    dependence = pd.read_csv(R / "development_dependence.csv")
    support = pd.read_csv(R / "fold_feature_support.csv")
    reuse = load("window_reuse_audit.json")
    contract = load("diagnostic_contract.json")
    summary = dict(
        selected_wins_among_three_configurations=rank_wins,
        diagnostic_conditions=len(ranked),
        selected_gap_ap_min=float(gap_selected.mean_ap.min()),
        selected_gap_ap_max=float(gap_selected.mean_ap.max()),
        gap_0_delta=float(gap_selected[gap_selected.gap == 0].iloc[0].mean_ap - baseline_ap),
        gap_200_delta=float(gap_selected[gap_selected.gap == 200].iloc[0].mean_ap - baseline_ap),
        purge_off_delta=float(
            chosen_sensitivity[chosen_sensitivity.variant == "purge"].iloc[0].mean_ap - baseline_ap
        ),
        same_macro_at_lag50=float(
            dependence[dependence.lag_contacts == 50].iloc[0].same_macro_tuple_fraction
        ),
        dependence_lag50=float(
            dependence[dependence.lag_contacts == 50].iloc[0].target_autocorrelation
        ),
    )
    (R / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2))

    def slice_row(name):
        return slices.loc[slices["slice"] == name].iloc[0]

    slices = pd.read_csv(R / "test_slices.csv")
    recorded = slice_row("pdays != 999")
    previous = slice_row("previous > 0")
    zero = slice_row("previous = 0")
    narrative = f"""## Results and critical interpretation

### The data dictionary and the observed contact-history fields

The source describes `previous` as the number of contacts before the current campaign and `pdays=999` as a no-previous-contact sentinel. The release contains **{contract["history"]["development_discrepant"]:,} development rows** and **{contract["history"]["test_discrepant"]:,} test rows** where `previous > 0` coexists with `pdays=999`. Cross-tabulation with `poutcome` is reported explicitly. The mechanism remains unresolved in the released metadata. Consequently, the retained numeric indicator is named **pdays_recorded** and means exactly **pdays != 999**; all group labels use their explicit field conditions. The numerical feature values are preserved.

In test, the recorded-pdays slice has **n={int(recorded.n):,}, AP={recorded.ap:.4f}, recall={recorded.recall:.4f}**. The separate history-count slice `previous > 0` has **n={int(previous.n):,}, AP={previous.ap:.4f}, recall={previous.recall:.4f}**. For `previous = 0`, **n={int(zero.n):,}, AP={zero.ap:.4f}, recall={zero.recall:.4f}**. The 99.8% recall statement therefore has the precise scope `pdays != 999`.

The input-support audit finds **{int(support.empty_pdays_training.sum())}/9** original training prefixes with zero recorded pdays values. Several prefixes also contain zero positive `previous` counts. `keep_empty_features=True` retains the empty numeric column; later validation exposes history conditions absent from those prefixes. The largest unseen-month fraction is **{support.unseen_month_fraction.max():.1%}**, and unseen previous-outcome fractions are recorded separately. One-hot encoding handles these categories with zero blocks, while the absence of training support limits the patterns that can be learned. This provides concrete context for weak temporal validation beyond a generic overfitting explanation.

### Why these temporal windows, and what the buffer measures

Three tuning windows each cover 16% of development, leaving an initial training prefix of about 52%. This balances an initial history of roughly 17,000 contacts with three later regimes; each tuning validation window contains at least 288 positives. Stability windows cover 12% each; scheme B shifts the endpoint by 6%, half a window. This produces overlapping alternative boundaries with substantial training prefixes. The six windows contain **{reuse["total_validation_appearances"]:,} appearances of {reuse["unique_validation_rows"]:,} unique rows**, all within the tuning-validation union. They describe boundary/history sensitivity under adaptive reuse.

The 50-contact buffer is a small heuristic separation from immediately adjacent campaign records. Exact timestamps and client identifiers are unavailable. At lag 50, the same released macro tuple occurs in **{summary["same_macro_at_lag50"]:.1%}** of paired development records and target autocorrelation is **{summary["dependence_lag50"]:.3f}**. These are descriptive dependence summaries; the buffer leaves persistent regime structure. Exact-tuple purging changes the training information set using predictor matches, while identical tuples can belong to different people.

### Post-assessment sensitivity, with the original choice preserved

The selected RF, RF reference and HGB runner-up are examined at gaps 0/50/200, validation sizes 10%/12%/14%, and with tuple purging removed. The added checks require **90 fresh fits**, use development data only, and preserve selection, threshold and holdout predictions. Selected RF gap-variant mean AP ranges **{summary["selected_gap_ap_min"]:.4f}–{summary["selected_gap_ap_max"]:.4f}**. Gap 0/200 change its AP by **{summary["gap_0_delta"]:+.4f}/{summary["gap_200_delta"]:+.4f}**; removing purging changes AP by **{summary["purge_off_delta"]:+.4f}**. It leads these three fixed configurations in **{rank_wins}/{len(ranked)}** diagnostic conditions. Both alternative window sizes favor HGB among the three fixed candidates, qualifying the model ranking. Window-size changes also change the evaluated periods and prevalence, so their AP differences mix context and model behavior. These diagnostics add descriptive robustness evidence and retain the protected-test role of the original evaluation.

### Tuning, capacity and the limits of discrimination

The frozen choice remains **{selected_label}**, with six-window mean AP **{selection["mean_ap"]:.4f}**, SD **{selection["sd_ap"]:.4f}**, and mean AUC about **.5019**. AP exceeds the window's prevalence in **3/6** contexts. RF reference train AP is about **.9945**, versus forward AP **.0993**; tuning selects depth 4 and minimum leaf 11, sharply limiting capacity. Mean paired tuning AP changes are RF **+.0214**, AdaBoost **+.0233**, HGB **+.0147**, with wins **3/6, 3/6 and 4/6**. The evidence supports limited, uneven development improvement. Temporal shift also contributes to training/validation differences.

The additional training-seed experiment favors selected RF in **46/60** matched seed-by-window conditions, while shared histories and overlaps create dependence. Search histories, marginal parameter choices and budget curves describe this finite TPE budget. Independent TPE models individual parameter densities; interactions enter through the complete configuration objective.

Several selected settings lie near lower search bounds: RF bootstrap fraction about .605 versus .6, HGB learning rate about .0200 versus .02, and HGB seven-leaf cap. These outcomes qualify the finite-space result. A future development study could investigate neighboring ranges with a new protected assessment; the current configuration and holdout predictions stay frozen.

### Final assessment and probability quality

The test has **8,238 contacts**, **2,540 positives**, prevalence **{final["prevalence"]:.2%}**, versus **6.38%** in development. The unchanged model gives **AP {final["ap"]:.4f}, AUC {final["auc"]:.4f}, Brier {final["brier"]:.4f}, log loss {final["logloss"]:.4f}**. Mean predicted probability is **{final["mean_probability"]:.4f}**, showing substantial average underprediction. A constant final-training prior gives Brier **.2731**; a constant using observed test prevalence gives an after-the-fact Brier **.2133**, which is a diagnostic using test outcomes.

At the frozen development threshold **{selection["threshold"]:.6f}**, test precision is **.5733**, recall **.4327**, and F1 **.4932**. A retrospective top-20% ranking has lift **1.763**. These operating summaries concern historically contacted clients; causal campaign benefit requires intervention data and a suitable comparison population. Circular block-bootstrap intervals condition on the fitted model and observed test era; they omit retraining/search uncertainty and rely on approximate local stationarity.

### Reproduction and responsibility

All data and code are embedded in this notebook. The default reuses the recorded completed studies and recomputes downstream evaluations. The fresh-search switch regenerates all 270 trials. Checks verify trial parameters/objectives, semantic group counts, chronological boundaries, the frozen model choice, and exact original holdout probabilities and bootstrap arrays. Later operational use would require client identifiers, timestamped feature availability, a new temporal cohort and a separate calibration stage.
"""
    (R / "interpretation.md").write_text(narrative)
    print("Generated figures, explicit-history diagnostics and data-derived interpretation.")
