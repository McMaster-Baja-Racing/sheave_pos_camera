import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def load_gaps(csv_path: Path):
    with csv_path.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or [])

        if {"primary_gap_px", "secondary_gap_px"} <= columns:
            unit = "px"
        elif {"primary_gap_in", "secondary_gap_in"} <= columns:
            unit = "in"
        else:
            raise ValueError("Missing gap columns")

        times = []
        primary = []
        secondary = []

        for row in reader:
            if "time_s" in columns:
                time = float(row["time_s"])
            else:
                time = int(row["frame_index"]) / 60.0

            times.append(time)
            primary.append(float(row[f"primary_gap_{unit}"]))
            secondary.append(float(row[f"secondary_gap_{unit}"]))

    if not times:
        raise ValueError("No measurements found")

    return times, primary, secondary, unit


def plot_csv(csv_path: Path, plots_dir: Path):
    times, primary, secondary, unit = load_gaps(csv_path)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        times, primary,
        color="red",
        label="Primary gap",
    )

    ax.plot(
        times, secondary,
        color="deepskyblue",
        label="Secondary gap",
    )

    ax.set_xlabel("Video time (s)")
    ax.set_ylabel(f"Sheave gap ({unit})")
    ax.set_title(f"CVT sheave gaps: {csv_path.stem}")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    plots_dir.mkdir(parents=True, exist_ok=True)
    output_path = plots_dir / f"{csv_path.stem}_travel.png"

    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return output_path


def main():
    results_dir = Path(__file__).resolve().parent
    plots_dir = results_dir / "plots"

    csv_files = sorted(results_dir.glob("*.csv"))

    if not csv_files:
        print("No CSV files found")
        return

    for csv_path in csv_files:
        try:
            output_path = plot_csv(csv_path, plots_dir)
            print(f"Saved {output_path}")
        except (OSError, ValueError, KeyError) as error:
            print(f"Skipping {csv_path.name}: {error}")


if __name__ == "__main__":
    main()