from __future__ import annotations

import altair as alt
import pandas as pd


def build_score_chart(results_df: pd.DataFrame) -> alt.Chart:
    """Build a simple sorted ATS score chart."""
    if results_df.empty:
        data = pd.DataFrame(columns=["filename", "ats_score"])
    else:
        if "error" in results_df.columns:
            source_df = results_df.loc[results_df["error"].isna()]
        else:
            source_df = results_df

        data = source_df.loc[:, ["filename", "ats_score"]].sort_values(
            by="ats_score", ascending=False
        ).reset_index(drop=True)

    chart = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("filename:N", sort=None, title="Resume"),
            y=alt.Y("ats_score:Q", scale=alt.Scale(domain=[0, 100]), title="ATS Score"),
            tooltip=[
                alt.Tooltip("filename:N", title="Resume"),
                alt.Tooltip("ats_score:Q", title="Score", format=".2f"),
            ],
            color=alt.Color("ats_score:Q", scale=alt.Scale(scheme="reds"), legend=None),
        )
        .properties(height=340)
    )

    return chart
