import pandas as pd
import os


# ============================================================
# TRAFFIC SIGNAL SIMULATION
# Fixed-Time vs AI Adaptive Signal
# ============================================================

INPUT_CSV = (
    "results/reports/signal_optimization.csv"
)

OUTPUT_CSV = (
    "results/reports/simulation_results.csv"
)

SUMMARY_FILE = (
    "results/reports/simulation_summary.txt"
)


# ============================================================
# CHECK INPUT
# ============================================================

if not os.path.exists(INPUT_CSV):

    print(
        "❌ Signal optimization CSV not found!"
    )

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

    print(
        "❌ Signal optimization data is empty."
    )

    raise SystemExit(1)


print()
print("=" * 60)
print("🚦 TRAFFIC SIGNAL SIMULATION")
print("=" * 60)

print(
    f"Traffic windows loaded: {len(df)}"
)


# ============================================================
# PARAMETERS
# ============================================================

CYCLE_TIME = 60

FIXED_GREEN = 30

MIN_GREEN = 20

MAX_GREEN = 50


# ============================================================
# TOTALS
# ============================================================

fixed_total_wait = 0

adaptive_total_wait = 0

fixed_total_served = 0

adaptive_total_served = 0


simulation_rows = []


# ============================================================
# PROCESS WINDOWS
# ============================================================

for _, row in df.iterrows():

    density = float(
        row["Average_Density"]
    )

    demand = float(
        row["Average_Vehicles"]
    )


    # ========================================================
    # FIXED SIGNAL
    # ========================================================

    fixed_red = (
        CYCLE_TIME
        - FIXED_GREEN
    )

    fixed_wait = (
        demand
        * (fixed_red / 2)
    )

    fixed_capacity = (
        FIXED_GREEN / 10
    )

    fixed_served = min(
        demand,
        fixed_capacity
    )


    # ========================================================
    # ADAPTIVE SIGNAL
    # ========================================================

    adaptive_green = float(
        row[
            "Recommended_Green_Time"
        ]
    )

    adaptive_green = max(
        MIN_GREEN,
        min(
            adaptive_green,
            MAX_GREEN
        )
    )

    adaptive_red = (
        CYCLE_TIME
        - adaptive_green
    )

    adaptive_wait = (
        demand
        * (adaptive_red / 2)
    )

    adaptive_capacity = (
        adaptive_green / 10
    )

    adaptive_served = min(
        demand,
        adaptive_capacity
    )


    # ========================================================
    # TOTALS
    # ========================================================

    fixed_total_wait += (
        fixed_wait
    )

    adaptive_total_wait += (
        adaptive_wait
    )

    fixed_total_served += (
        fixed_served
    )

    adaptive_total_served += (
        adaptive_served
    )


    # ========================================================
    # SAVE ROW
    # ========================================================

    simulation_rows.append({

        "Time_Seconds":
            row["Time_Seconds"],

        "Traffic_Density":
            round(
                density,
                2
            ),

        "Average_Vehicles":
            round(
                demand,
                2
            ),

        "Fixed_Green_Time":
            FIXED_GREEN,

        "Adaptive_Green_Time":
            round(
                adaptive_green,
                2
            ),

        "Fixed_Estimated_Wait":
            round(
                fixed_wait,
                2
            ),

        "Adaptive_Estimated_Wait":
            round(
                adaptive_wait,
                2
            ),

        "Fixed_Vehicles_Served":
            round(
                fixed_served,
                2
            ),

        "Adaptive_Vehicles_Served":
            round(
                adaptive_served,
                2
            )
    })


# ============================================================
# DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    simulation_rows
)


# ============================================================
# IMPROVEMENT
# ============================================================

if fixed_total_wait > 0:

    waiting_time_improvement = (

        (
            fixed_total_wait
            - adaptive_total_wait
        )

        / fixed_total_wait

    ) * 100

else:

    waiting_time_improvement = 0


if fixed_total_served > 0:

    service_improvement = (

        (
            adaptive_total_served
            - fixed_total_served
        )

        / fixed_total_served

    ) * 100

else:

    service_improvement = 0


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# RESULTS
# ============================================================

print()
print("📊 SIMULATION RESULTS")
print("-" * 60)

print(
    f"Fixed Green Time        : "
    f"{FIXED_GREEN} seconds"
)

print(
    f"Adaptive Green Range    : "
    f"{results_df['Adaptive_Green_Time'].min():.1f}"
    f" - "
    f"{results_df['Adaptive_Green_Time'].max():.1f}"
    f" seconds"
)

print()

print(
    f"Fixed Estimated Wait    : "
    f"{fixed_total_wait:.2f}"
)

print(
    f"Adaptive Estimated Wait : "
    f"{adaptive_total_wait:.2f}"
)

print()

print(
    f"Fixed Vehicles Served   : "
    f"{fixed_total_served:.2f}"
)

print(
    f"Adaptive Vehicles Served: "
    f"{adaptive_total_served:.2f}"
)

print()

print(
    f"⏱️ Waiting Improvement   : "
    f"{waiting_time_improvement:.2f}%"
)

print(
    f"🚗 Service Improvement   : "
    f"{service_improvement:.2f}%"
)


# ============================================================
# SUMMARY REPORT
# ============================================================

with open(
    SUMMARY_FILE,
    "w"
) as file:

    file.write(
        "AI-POWERED TRAFFIC FLOW OPTIMIZATION\n"
    )

    file.write(
        "TRAFFIC SIGNAL SIMULATION\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        "Simulation Parameters\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    file.write(
        f"Cycle Time: "
        f"{CYCLE_TIME} seconds\n"
    )

    file.write(
        f"Fixed Green Time: "
        f"{FIXED_GREEN} seconds\n"
    )

    file.write(
        f"Adaptive Minimum Green: "
        f"{MIN_GREEN} seconds\n"
    )

    file.write(
        f"Adaptive Maximum Green: "
        f"{MAX_GREEN} seconds\n\n"
    )

    file.write(
        "Performance Comparison\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    file.write(
        f"Fixed Estimated Wait: "
        f"{fixed_total_wait:.2f}\n"
    )

    file.write(
        f"Adaptive Estimated Wait: "
        f"{adaptive_total_wait:.2f}\n"
    )

    file.write(
        f"Waiting-Time Improvement: "
        f"{waiting_time_improvement:.2f}%\n\n"
    )

    file.write(
        f"Fixed Vehicles Served: "
        f"{fixed_total_served:.2f}\n"
    )

    file.write(
        f"Adaptive Vehicles Served: "
        f"{adaptive_total_served:.2f}\n"
    )

    file.write(
        f"Service Improvement: "
        f"{service_improvement:.2f}%\n\n"
    )

    file.write(
        "Interpretation\n"
    )

    file.write(
        "-" * 60 + "\n"
    )

    file.write(
        "The adaptive controller adjusts "
        "green-time allocation according "
        "to detected traffic density.\n"
    )

    file.write(
        "The fixed-time controller uses "
        "a constant 30-second green interval.\n"
    )

    file.write(
        "This simulation is a prototype "
        "evaluation and does not directly "
        "control real-world traffic signals.\n"
    )


# ============================================================
# DONE
# ============================================================

print()
print("=" * 60)
print("✅ SIGNAL SIMULATION COMPLETED")
print("=" * 60)

print(
    f"📁 Results : {OUTPUT_CSV}"
)

print(
    f"📄 Summary : {SUMMARY_FILE}"
)

print("=" * 60)