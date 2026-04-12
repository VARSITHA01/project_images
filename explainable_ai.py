import shap
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os


def run_shap(model, X):

    # =========================
    # Create output folder
    # =========================
    os.makedirs("visuals", exist_ok=True)

    # =========================
    # SHAP Explainer
    # =========================
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Binary classifier correction
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # For expected value correction
    expected_value = explainer.expected_value
    if isinstance(expected_value, list) or isinstance(expected_value, np.ndarray):
        expected_value = expected_value[1] if len(np.atleast_1d(expected_value)) > 1 else expected_value[0]

    # =========================
    # 1. Summary Plot
    # =========================
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("visuals/shap_summary.png", dpi=300)
    plt.close()

    # =========================
    # 2. Bar Plot
    # =========================
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, plot_type='bar', show=False)
    plt.tight_layout()
    plt.savefig("visuals/shap_bar.png", dpi=300)
    plt.close()

    # =========================
    # 3. Waterfall Plot
    # =========================
    sample_index = 0

    explanation = shap.Explanation(
        values=shap_values[sample_index],
        base_values=expected_value,
        data=X.iloc[sample_index],
        feature_names=X.columns
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, show=False)
    plt.tight_layout()
    plt.savefig("visuals/shap_waterfall.png", dpi=300)
    plt.close()

    # =========================
    # 4. Force Plot Interactive
    # =========================
    shap.initjs()

    force_plot = shap.force_plot(
        expected_value,
        shap_values[sample_index],
        X.iloc[sample_index]
    )

    shap.save_html("visuals/shap_force_plot.html", force_plot)

    # =========================
    # 5. Dependence Plot
    # =========================
    feature_importance = np.abs(shap_values).mean(axis=0)
    top_feature = X.columns[np.argmax(feature_importance)]

    plt.figure(figsize=(10, 6))
    shap.dependence_plot(top_feature, shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig("visuals/shap_dependence.png", dpi=300)
    plt.close()

    # =========================
    # 6. Automatic Explanation Text
    # =========================
    feature_df = pd.DataFrame({
        'Feature': X.columns,
        'SHAP Value': shap_values[sample_index]
    })

    feature_df['Absolute SHAP'] = feature_df['SHAP Value'].abs()

    feature_df = feature_df.sort_values(
        by='Absolute SHAP',
        ascending=False
    )

    top5 = feature_df.head(5)

    explanation_lines = []
    explanation_lines.append("Explainable AI Interpretation for First Prediction:\n")

    for _, row in top5.iterrows():

        feature = row['Feature']
        value = row['SHAP Value']

        if value > 0:
            direction = "increased"
        else:
            direction = "decreased"

        explanation_lines.append(
            f"{feature} {direction} prediction influence by {round(abs(value), 4)}."
        )

    # Final summary sentence
    most_important = top5.iloc[0]['Feature']

    explanation_lines.append(
        f"\nMost influential feature for this prediction is {most_important}."
    )

    # Save explanation
    with open("visuals/shap_explanation.txt", "w") as f:
        for line in explanation_lines:
            f.write(line + "\n")

    # =========================
    # Print explanation directly
    # =========================
    print("\nExplainable AI Interpretation:")
    for line in explanation_lines:
        print(line)

    print("\nSaved outputs inside visuals folder.")