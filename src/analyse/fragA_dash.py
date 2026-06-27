import json
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go


# ---------------------------------------------------
# Get results directory
# ---------------------------------------------------

def get_results_dir(pixel_resolution):

    root = Path(__file__).parents[2]
    return root / f"data/results/fragA/{pixel_resolution}"


# ---------------------------------------------------
# Load JSON files
# ---------------------------------------------------

def load_data(results_dir):

    rows = []

    for file in results_dir.glob("*.json"):
        try:
            with open(file) as f:
                data = json.load(f)

            rows.append({
                "file": file.name,
                "total_fragments": data.get("total_fragments"),

                "pixels_min": data.get("pixels_per_clump", {}).get("min"),
                "pixels_max": data.get("pixels_per_clump", {}).get("max"),
                "pixels_mean": data.get("pixels_per_clump", {}).get("mean"),

                "area_min": data.get("area_m2", {}).get("min"),
                "area_max": data.get("area_m2", {}).get("max"),
                "area_mean": data.get("area_m2", {}).get("mean"),

                "perimeter_min": data.get("perimeter_m", {}).get("min"),
                "perimeter_max": data.get("perimeter_m", {}).get("max"),
                "perimeter_mean": data.get("perimeter_m", {}).get("mean"),
            })

        except Exception as e:
            print(f"Skipping {file.name}: {e}")

    return pd.DataFrame(rows)


# ---------------------------------------------------
# Compute regression
# ---------------------------------------------------

def compute_scaling(df, variable):

    data = df[["total_fragments", variable]]

    x = np.log10(data["total_fragments"])

    if variable == "area_mean" or variable == "area_max" or variable == "area_min":
        y = np.log10(data[variable]/10000)  # Convert m² to hectares
    else:
        y = np.log10(data[variable])

    slope, intercept = np.polyfit(x, y, 1)

    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept

    return x, y, x_line, y_line, slope


# ---------------------------------------------------
# Build dashboard
# ---------------------------------------------------

def build_dashboard(df):

    variables = [
        "area_mean",
        "area_max",
        "area_min",
        "perimeter_mean",
        "perimeter_max",
        "perimeter_min",
        "pixels_mean",
        "pixels_max",
        "pixels_min",
    ]

    fig = go.Figure()

    buttons = []

    for i, var in enumerate(variables):

        x, y, x_line, y_line, slope = compute_scaling(df, var)

        visible = [False] * (len(variables) * 2)

        visible[i*2] = True
        visible[i*2 + 1] = True

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name=f"{var} data",
                visible=(i == 0),
                hovertext=df["file"],
            )
        )

        # fig.add_trace(
        #     go.Scatter(
        #         x=x_line,
        #         y=y_line,
        #         mode="lines",
        #         name=f"{var} fit (slope={slope:.3f})",
        #         visible=(i == 0),
        #     )
        # )

        buttons.append(
            dict(
                label=var,
                method="update",
                args=[{"visible": visible},
                      {"title": f"log10({var}) vs log10(total_fragments)"}]
            )
        )

    fig.update_layout(

        title="Fragmentation Scaling Explorer",

        xaxis_title="log10(total_fragments)",
        yaxis_title="log10(variable)",

        template="plotly_white",

        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=0.02,
                y=1.15
            )
        ]
    )

    fig.show()


# ---------------------------------------------------
# Main
# ---------------------------------------------------

def main():

    pixel_resolution = 30

    results_dir = get_results_dir(pixel_resolution)

    df = load_data(results_dir)

    print("Loaded rows:", len(df))

    build_dashboard(df)


if __name__ == "__main__":
    main()