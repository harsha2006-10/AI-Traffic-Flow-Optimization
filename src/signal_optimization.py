import pandas as pd
import os


# ============================================================
# AI TRAFFIC SIGNAL OPTIMIZATION
# ============================================================

INPUT_CSV = (
    "results/reports/traffic_density.csv"
)

OUTPUT_CSV = (
    "results/reports/signal_optimization.csv"
)

SUMMARY_FILE = (
    "results/reports/signal_summary.txt"
)


# ============================================================
# CHECK INPUT
# ============================================================

if not os.path.exists(INPUT_CSV):

    print("❌ Traffic density CSV not found!")

    print(
        f"Expected: {INPUT_CSV}"
    )

    raise SystemExit(1)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    INPUT_CSV
)


if df.empty:

    print("❌ Traffic density CSV is empty.")

    raise SystemExit(1)


print()
print("=" * 60)
print("🧠 AI TRAFFIC SIGNAL OPTIMIZATION")
print("=" * 60)

print(
    f"📊 Frames loaded: {len(df)}"
)


# ============================================================
# CREATE TIME WINDOWS
# ============================================================

df["Time_Window"] = (
    df["Time_Seconds"] // 5
).astype(int)


window_data = (

    df.groupby("Time_Window")

    .agg(
        Average_Vehicles=(
            "Vehicle_Count",
            "mean"
        ),

        Maximum_Vehicles=(
            "Vehicle_Count",
            "max"
        ),

        Average_Density=(
            "Density_Percent",
            "mean"
        )
    )

    .reset_index()
)


# ============================================================
# TIME
# ============================================================

window_data["Time_Seconds"] = (
    window_data["Time_Window"] * 5
)


# ============================================================
# CONGESTION
# ============================================================

def get_congestion(
    density
):

    if density < 33:

        return "LOW"

    elif density < 66:

        return "MEDIUM"

    else:

        return "HIGH"


window_data[
    "Congestion_Level"
] = (

    window_data[
        "Average_Density"
    ]

    .apply(
        get_congestion
    )
)


# ============================================================
# ADAPTIVE GREEN TIME
# ============================================================

def calculate_green_time(
    density
):

    minimum_green = 30

    maximum_green = 50

    green_time = (
        minimum_green
        + density * 0.30
    )

    green_time = max(
        minimum_green,
        min(
            green_time,
            maximum_green
        )
    )

    return round(
        green_time,
        1
    )


window_data[
    "Recommended_Green_Time"
] = (

    window_data[
        "Average_Density"
    ]

    .apply(
        calculate_green_time
    )
)


# ============================================================
# FIXED SIGNAL
# ============================================================

window_data[
    "Fixed_Green_Time"
] = 30


# ============================================================
# DIFFERENCE
# ============================================================

window_data[
    "Green_Time_Difference"
] = (

    window_data[
        "Recommended_Green_Time"
    ]

    -

    window_data[
        "Fixed_Green_Time"
    ]
)


# ============================================================
# SAVE
# ============================================================

window_data.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# STATISTICS
# ============================================================

average_green = (
    window_data[
        "Recommended_Green_Time"
    ].mean()
)

minimum_green = (
    window_data[
        "Recommended_Green_Time"
    ].min()
)

maximum_green = (
    window_data[
        "Recommended_Green_Time"
    ].max()
)

average_density = (
    window_data[
        "Average_Density"
    ].mean()
)


# ============================================================
# CONGESTION
# ============================================================

congestion_distribution = (
    window_data[
        "Congestion_Level"
    ]
    .value_counts()
)


# ============================================================
# DISPLAY
# ============================================================

print()
print("📈 OPTIMIZATION RESULTS")
print("-" * 60)

print(
    f"Average Traffic Density : "
    f"{average_density:.2f}%"
)

print(
    f"Average Green Time      : "
    f"{average_green:.1f} sec"
)

print(
    f"Minimum Green Time      : "
    f"{minimum_green:.1f} sec"
)

print(
    f"Maximum Green Time      : "
    f"{maximum_green:.1f} sec"
)


print()
print("🚦 CONGESTION WINDOWS")
print("-" * 60)


for level in [
    "LOW",
    "MEDIUM",
    "HIGH"
]:

    count = congestion_distribution.get(
        level,
        0
    )

    print(
        f"{level:<8}: {count} windows"
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

with open(
    SUMMARY_FILE,
    "w"
) as file:

    file.write(
        "AI-POWERED TRAFFIC FLOW OPTIMIZATION\n"
    )

    file.write(
        "SIGNAL OPTIMIZATION SUMMARY\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Frames analyzed: {len(df)}\n"
    )

    file.write(
        f"Time windows: {len(window_data)}\n"
    )

    file.write(
        f"Average traffic density: "
        f"{average_density:.2f}%\n"
    )

    file.write(
        f"Average recommended green time: "
        f"{average_green:.1f} seconds\n"
    )

    file.write(
        f"Minimum green time: "
        f"{minimum_green:.1f} seconds\n"
    )

    file.write(
        f"Maximum green time: "
        f"{maximum_green:.1f} seconds\n\n"
    )

    file.write(
        "Congestion Distribution\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    for level in [
        "LOW",
        "MEDIUM",
        "HIGH"
    ]:

        count = congestion_distribution.get(
            level,
            0
        )

        file.write(
            f"{level}: {count} windows\n"
        )


# ============================================================
# DONE
# ============================================================

print()
print("✅ SIGNAL OPTIMIZATION COMPLETED!")

print(
    f"📁 Results: {OUTPUT_CSV}"
)

print(
    f"📄 Summary: {SUMMARY_FILE}"
)