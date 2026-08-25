import pandas as pd
import os

# -----------------------------
# 1. Load traffic data
# -----------------------------
csv_file = "results/reports/traffic_density.csv"

if not os.path.exists(csv_file):
    print("❌ Traffic CSV file not found!")
    exit()

df = pd.read_csv(csv_file)

print("🚦 TRAFFIC DATA ANALYSIS")
print("=" * 40)

# -----------------------------
# 2. Basic statistics
# -----------------------------
average_vehicles = df["Vehicle_Count"].mean()
maximum_vehicles = df["Vehicle_Count"].max()
minimum_vehicles = df["Vehicle_Count"].min()

print(f"Total Frames       : {len(df)}")
print(f"Average Vehicles   : {average_vehicles:.2f}")
print(f"Maximum Vehicles   : {maximum_vehicles}")
print(f"Minimum Vehicles   : {minimum_vehicles}")

# -----------------------------
# 3. Congestion distribution
# -----------------------------
print()
print("📊 CONGESTION DISTRIBUTION")
print("=" * 40)

congestion_counts = df["Congestion_Level"].value_counts()

for level in ["LOW", "MEDIUM", "HIGH"]:

    count = congestion_counts.get(level, 0)

    percentage = (count / len(df)) * 100

    print(
        f"{level:<8}: "
        f"{count:>5} frames "
        f"({percentage:.2f}%)"
    )

# -----------------------------
# 4. Peak traffic
# -----------------------------
peak_row = df.loc[df["Vehicle_Count"].idxmax()]

print()
print("🔥 PEAK TRAFFIC")
print("=" * 40)

print(f"Time           : {peak_row['Time_Seconds']:.2f} seconds")
print(f"Vehicles       : {int(peak_row['Vehicle_Count'])}")
print(f"Density        : {peak_row['Density_Percent']:.2f}%")
print(f"Congestion     : {peak_row['Congestion_Level']}")

# -----------------------------
# 5. Save summary
# -----------------------------
summary_file = "results/reports/traffic_summary.txt"

with open(summary_file, "w") as file:

    file.write("AI TRAFFIC FLOW OPTIMIZATION\n")
    file.write("TRAFFIC ANALYSIS SUMMARY\n")
    file.write("=" * 40 + "\n\n")

    file.write(f"Total Frames: {len(df)}\n")
    file.write(f"Average Vehicles: {average_vehicles:.2f}\n")
    file.write(f"Maximum Vehicles: {maximum_vehicles}\n")
    file.write(f"Minimum Vehicles: {minimum_vehicles}\n\n")

    file.write("Congestion Distribution\n")
    file.write("-" * 40 + "\n")

    for level in ["LOW", "MEDIUM", "HIGH"]:

        count = congestion_counts.get(level, 0)
        percentage = (count / len(df)) * 100

        file.write(
            f"{level}: {count} frames "
            f"({percentage:.2f}%)\n"
        )

    file.write("\nPeak Traffic\n")
    file.write("-" * 40 + "\n")

    file.write(
        f"Time: {peak_row['Time_Seconds']:.2f} seconds\n"
    )

    file.write(
        f"Vehicles: {int(peak_row['Vehicle_Count'])}\n"
    )

    file.write(
        f"Density: {peak_row['Density_Percent']:.2f}%\n"
    )

    file.write(
        f"Congestion: {peak_row['Congestion_Level']}\n"
    )

print()
print("✅ Analysis completed!")
print(f"📄 Summary saved to: {summary_file}")