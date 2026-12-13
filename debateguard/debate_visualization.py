import matplotlib.pyplot as plt

from debateguard.loader import load_all_experiments
from debateguard.debate_impact import analyze_experiment


def plot_accuracy_comparison():

    experiments = load_all_experiments()

    names = []
    initial_accuracy = []
    final_accuracy = []

    for name, data in experiments.items():

        if not data.get("results"):
            continue

        metrics = analyze_experiment(data)

        names.append(name)
        initial_accuracy.append(metrics["initial_accuracy"] * 100)
        final_accuracy.append(metrics["final_accuracy"] * 100)

    x = range(len(names))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        [i - width / 2 for i in x],
        initial_accuracy,
        width,
        label="Initial Accuracy"
    )

    plt.bar(
        [i + width / 2 for i in x],
        final_accuracy,
        width,
        label="Final Accuracy"
    )

    plt.xticks(list(x), names)
    plt.ylabel("Accuracy (%)")
    plt.title("Initial vs Final Accuracy Across MAD Experiments")
    plt.ylim(0, 110)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("debate_accuracy_comparison.png", dpi=300)
    plt.close()

from debateguard.debate_impact import analyze_experiment


def plot_debate_impact():

    experiments = load_all_experiments()

    names = []
    improved = []
    degraded = []
    unchanged = []

    for name, data in experiments.items():

        if not data.get("results"):
            continue

        metrics = analyze_experiment(data)

        names.append(name)
        improved.append(metrics["improved"])
        degraded.append(metrics["degraded"])
        unchanged.append(metrics["unchanged"])

    x = range(len(names))
    width = 0.25

    plt.figure(figsize=(10, 6))

    plt.bar(
        [i - width for i in x],
        improved,
        width,
        label="Improved"
    )

    plt.bar(
        list(x),
        degraded,
        width,
        label="Degraded"
    )

    plt.bar(
        [i + width for i in x],
        unchanged,
        width,
        label="Unchanged"
    )

    plt.xticks(list(x), names)
    plt.ylabel("Number of Questions")
    plt.title("Impact of Debate on Answer Correctness")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("debate_impact_comparison.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    plot_accuracy_comparison()
    plot_debate_impact()