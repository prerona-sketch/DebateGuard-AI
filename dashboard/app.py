import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd

from debateguard.loader import load_experiment, load_all_experiments
from debateguard.analytics import (
    get_overview,
    get_consensus_statistics,
    get_answer_changes,
    get_memory_statistics,
    get_comparison_summary,
    get_failure_analysis,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DebateGuard AI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ DebateGuard AI")
st.caption("Inspect, evaluate, and debug multi-agent LLM debates.")


# --------------------------------------------------
# LOAD EXPERIMENT
# --------------------------------------------------

@st.cache_data
def load_data():
    return load_experiment()

@st.cache_data
def load_all_data():
    return load_all_experiments()


try:
    data = load_data()
except Exception as error:
    st.error(f"Could not load experiment data: {error}")
    st.stop()

try:
    all_experiments = load_all_data()
    comparison_summary = get_comparison_summary(all_experiments)
except Exception as error:
    st.error(f"Could not load comparison data: {error}")
    st.stop()

overview = get_overview(data)
consensus = get_consensus_statistics(data)
answer_changes = get_answer_changes(data)
memory = get_memory_statistics(data)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    [
        "Overview",
        "Experiment Comparison",
        "Debate Inspector",
        "Consensus Analysis",
        "Memory Inspector",
	    "Failure Analysis",
        "Debate Impact"
    ],
)

st.sidebar.divider()
st.sidebar.caption("Experiment: MAD Subjective")
st.sidebar.caption("Dataset: GSM8K")
st.sidebar.caption("Agents: 3")
st.sidebar.caption("Debate rounds: 2")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Experiment Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{overview['accuracy'] * 100:.1f}%"
    )

    col2.metric(
        "Questions",
        overview["total_questions"]
    )

    col3.metric(
        "Consensus Rate",
        f"{consensus['consensus_rate'] * 100:.1f}%"
    )

    col4.metric(
        "Answer Changes",
        len(answer_changes)
    )

    st.divider()

    st.subheader("Token Usage")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Tokens", f"{overview['total_tokens']:,}")
    col2.metric("Input Tokens", f"{overview['input_tokens']:,}")
    col3.metric("Output Tokens", f"{overview['output_tokens']:,}")

    st.subheader("Memory Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Memories Kept", memory["kept"])
    col2.metric("Memories Discarded", memory["discarded"])
    col3.metric(
        "Retention Rate",
        f"{memory['retention_rate'] * 100:.1f}%"
    )

    st.progress(memory["retention_rate"])

    st.subheader("Runtime")

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Time per Question",
        f"{overview['average_time']:.2f} seconds"
    )

    col2.metric(
        "Total Experiment Time",
        f"{overview['average_time'] * overview['total_questions'] / 60:.2f} minutes"
    )

    st.info(
        "These metrics describe the loaded 20-question experiment. "
        "They are not benchmark-wide performance guarantees."
    )


# --------------------------------------------------
# DEBATE INSPECTOR
# --------------------------------------------------

elif page == "Debate Inspector":

    st.header("Debate Inspector")

    results = data["results"]

    selected_id = st.selectbox(
        "Select a question",
        options=[str(r["id"]) for r in results],
    )

    result = next(
        r for r in results if str(r["id"]) == selected_id
    )

    st.subheader(f"Question ID: {selected_id}")

    st.write(result["question"])

    col1, col2 = st.columns(2)

    col1.metric("Ground Truth", str(result["ground_truth"]))
    col2.metric("Final Prediction", str(result["pred"]))

    st.divider()

    log = result.get("detailed_log")

    if not log:
        st.warning("Detailed debate log is unavailable.")
    else:
        for round_data in log.get("rounds", []):

            round_number = round_data.get("round")

            with st.expander(
                f"Round {round_number}",
                expanded=True,
            ):

                st.write(
                    "**Consensus:**",
                    "Reached" if round_data.get("consensus") else "Not reached"
                )

                st.write(
                    "**Common answer:**",
                    round_data.get("common_answer")
                )

                for index, agent in enumerate(
                    round_data.get("agents", [])
                ):

                    response = agent.get("response", {})

                    st.markdown(f"#### Agent {index + 1}")

                    st.write(
                        "**Answer:**",
                        response.get("answer", "Not available")
                    )

                    st.write(
                        "**Perplexity:**",
                        round(agent.get("perplexity", 0), 5)
                    )

                    with st.expander("View reasoning and prompt"):

                        st.markdown("**Reasoning**")

                        st.write(
                            response.get("think", "Not available")
                        )

                        st.markdown("**Prompt**")

                        st.text(agent.get("prompt", ""))

                    st.divider()


# --------------------------------------------------
# CONSENSUS ANALYSIS
# --------------------------------------------------

elif page == "Consensus Analysis":

    st.header("Consensus Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rounds", consensus["total_rounds"])

    col2.metric(
        "Consensus Reached",
        consensus["consensus_rounds"]
    )

    col3.metric(
        "Consensus Rate",
        f"{consensus['consensus_rate'] * 100:.1f}%"
    )

    st.divider()

    st.subheader("Consensus by Round")

    consensus_df = pd.DataFrame(consensus["details"])

    if not consensus_df.empty:

        round_summary = (
            consensus_df.groupby("round")["consensus"]
            .agg(["sum", "count"])
            .reset_index()
        )

        round_summary["consensus_rate"] = (
            round_summary["sum"] / round_summary["count"] * 100
        )

        st.bar_chart(
            round_summary.set_index("round")["consensus_rate"]
        )

        st.dataframe(
            consensus_df,
            use_container_width=True,
        )

    st.divider()

    st.subheader("Agent Answer Changes")

    if answer_changes:

        changes_df = pd.DataFrame(answer_changes)

        st.write(
            f"**{len(answer_changes)}** agent answer changes "
            "between the first and last rounds."
        )

        st.dataframe(
            changes_df,
            use_container_width=True,
        )

    else:
        st.info("No answer changes found.")


# --------------------------------------------------
# MEMORY INSPECTOR
# --------------------------------------------------

elif page == "Memory Inspector":

    st.header("Memory Inspector")

    col1, col2, col3 = st.columns(3)

    col1.metric("Kept", memory["kept"])
    col2.metric("Discarded", memory["discarded"])
    col3.metric(
        "Retention Rate",
        f"{memory['retention_rate'] * 100:.1f}%"
    )

    st.divider()

    selected_id = st.selectbox(
        "Choose a question to inspect",
        options=[str(r["id"]) for r in data["results"]],
        key="memory_question",
    )

    result = next(
        r for r in data["results"]
        if str(r["id"]) == selected_id
    )

    st.subheader(f"Memory decisions for Question {selected_id}")

    for round_index, round_masks in enumerate(
        result.get("mask_history", [])
    ):

        round_number = round_index + 1

        st.markdown(f"#### Round {round_number}")

        decisions = []

        def collect_decisions(value):
            if isinstance(value, bool):
                decisions.append(value)

            elif isinstance(value, list):
                for item in value:
                    collect_decisions(item)

        collect_decisions(round_masks)

        if not decisions:
            st.info("No pruning decisions recorded for this round.")
            continue

        for index, decision in enumerate(decisions):

            status = "Retained" if decision else "Discarded"

            st.write(
                f"Agent {index + 1}: **{status}**"
            )


    st.divider()

    st.subheader("How to interpret memory decisions")

    st.markdown(
        """
        - **True:** The memory was retained.
        - **False:** The memory was discarded.
        - **Empty list:** No pruning decision was recorded.
        """
    )


# --------------------------------------------------
# EXPERIMENT COMPARISON
# --------------------------------------------------

elif page == "Experiment Comparison":

    st.header("Experiment Comparison")

    st.caption(
        "Compare Standard, Subjective, and Objective "
        "Multi-Agent Debate strategies."
    )

    comparison_df = pd.DataFrame(comparison_summary)

    st.subheader("Performance Overview")

    st.dataframe(
        comparison_df[
            [
                "Experiment",
                "Accuracy (%)",
                "Questions",
                "Consensus Rate (%)",
                "Avg Time (seconds)",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Accuracy Comparison")

    accuracy_chart = comparison_df.set_index("Experiment")[
        "Accuracy (%)"
    ]

    st.bar_chart(accuracy_chart)

    st.subheader("Token Usage Comparison")

    token_df = comparison_df.set_index("Experiment")[
        ["Input Tokens", "Output Tokens"]
    ]

    st.bar_chart(token_df)

    st.divider()

    st.subheader("Runtime Comparison")

    runtime_df = comparison_df.set_index("Experiment")[
        "Avg Time (seconds)"
    ]

    st.bar_chart(runtime_df)

    st.subheader("Consensus Comparison")

    consensus_df = comparison_df.set_index("Experiment")[
        "Consensus Rate (%)"
    ]

    st.bar_chart(consensus_df)

    st.divider()

    st.subheader("Memory Pruning Comparison")

    memory_df = comparison_df[
        [
            "Experiment",
            "Memories Kept",
            "Memories Masked",
            "Mask Rate (%)",
        ]
    ]

    st.dataframe(
        memory_df,
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "Memory pruning statistics should be interpreted only "
        "for experiments that use a memory-pruning strategy. "
        "Standard MAD does not use the same pruning mechanism."
    )

    st.divider()

    st.subheader("Experiment Insights")

    best_accuracy = comparison_df.loc[
        comparison_df["Accuracy (%)"].idxmax()
    ]

    lowest_tokens = comparison_df.loc[
        comparison_df["Total Tokens"].idxmin()
    ]

    fastest = comparison_df.loc[
        comparison_df["Avg Time (seconds)"].idxmin()
    ]

    st.write(
        f"**Highest accuracy:** {best_accuracy['Experiment']} "
        f"({best_accuracy['Accuracy (%)']}%)"
    )

    st.write(
        f"**Lowest token usage:** {lowest_tokens['Experiment']} "
        f"({lowest_tokens['Total Tokens']:,} tokens)"
    )

    st.write(
        f"**Fastest experiment:** {fastest['Experiment']} "
        f"({fastest['Avg Time (seconds)']} seconds per question)"
    )

    st.caption(
        "Results are based on 20 GSM8K questions per experiment."
    )


# --------------------------------------------------
# FAILURE ANALYSIS
# --------------------------------------------------

elif page == "Failure Analysis":
    st.title("Agent Failure Analysis")
    st.write(
        "Identify incorrect final predictions and inspect how agents "
        "answered and reached consensus across debate rounds."
    )

    experiment_name = st.selectbox(
        "Select Experiment",
        list(all_experiments.keys()),
        key="failure_experiment",
    )

    experiment_data = all_experiments[experiment_name]
    failures = get_failure_analysis(experiment_data)

    st.subheader(f"Failure Summary: {experiment_name}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Incorrect Predictions", len(failures))

    with col2:
        total_questions = len(experiment_data["results"])
        error_rate = (
            len(failures) / total_questions * 100
            if total_questions else 0
        )
        st.metric("Error Rate", f"{error_rate:.1f}%")

    if not failures:
        st.success(
            "No incorrect predictions found in this experiment!"
        )
    else:
        st.warning(
            f"Found {len(failures)} incorrect predictions. "
            "Inspect the cases below to understand where the debate "
            "may have gone wrong."
        )

        for failure in failures:
            with st.expander(
                f"Question {failure['Question ID']} — "
                f"Expected: {failure['Ground Truth'].split('####')[-1].strip()} "
                f"| Predicted: {failure['Final Prediction']}"
            ):
                st.markdown("**Question**")
                st.write(failure["Question"])

                st.markdown("**Ground Truth**")
                st.write(
                    failure["Ground Truth"].split("####")[-1].strip()
                )

                st.markdown("**Final Prediction**")
                st.write(failure["Final Prediction"])

                st.divider()
                st.markdown("### Debate Trace")

                for round_data in failure["Rounds"]:
                    st.markdown(
                        f"#### Round {round_data['Round']}"
                    )

                    st.write(
                        f"Consensus: {round_data['Consensus']}"
                    )
                    st.write(
                        f"Common Answer: {round_data['Common Answer']}"
                    )

                    agent_rows = []

                    for agent in round_data["Agents"]:
                        agent_rows.append({
                            "Agent": agent["Agent"],
                            "Answer": agent["Answer"],
                            "Changed Answer": (
                                "Yes" if agent["Changed Answer"] else "No"
                            ),
                            "Perplexity": agent["Perplexity"],
                        })

                    st.dataframe(
                        agent_rows,
                        use_container_width=True,
                        hide_index=True,
                    )

                    for agent in round_data["Agents"]:
                        with st.expander(
                            f"{agent['Agent']} - Reasoning"
                        ):
                            st.write(agent["Reasoning"])

# --------------------------------------------------
# DEBATE IMPACT
# --------------------------------------------------
elif page == "Debate Impact":
    from debateguard.debate_impact import analyze_experiment

    st.header("Does Debate Help?")

    rows = []
    for name, exp in all_experiments.items():
        m = analyze_experiment(exp)
        rows.append({
            "Experiment": name,
            "Round 1 accuracy (%)": m["initial_accuracy"] * 100,
            "Final accuracy (%)": m["final_accuracy"] * 100,
            "Improved": m["improved"],
            "Degraded": m["degraded"],
            "Wrong consensus": m["false_consensus"],
        })

    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Based on 20 GSM8K questions per method, one seed.")