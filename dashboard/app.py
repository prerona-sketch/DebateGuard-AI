import sys
import io
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
import base64

from debateguard.loader import load_experiment, load_all_experiments
from debateguard.analytics import (
    get_overview,
    get_consensus_statistics,
    get_answer_changes,
    get_memory_statistics,
    get_comparison_summary,
    get_failure_analysis,
)
from debateguard.rag.answerer import ask_debate_logs
from debateguard.live.failure_explainer import explain_failure
from debateguard.live.debate import run_debate
from debateguard.live.storage import save_debate
from debateguard.live.leaderboard import (
    evaluate_debate,
    update_leaderboard,
    get_rankings,
)
from debateguard.live.human_challenge import (
    run_human_challenge,
    run_group_challenge,
)
from debateguard.live.speech import generate_speech
from debateguard.live.voice import transcribe_audio
from audio_recorder_streamlit import audio_recorder

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DebateGuard AI",
    page_icon="🛡️",
    layout="wide",
)
st.markdown("""
<style>
/* Main dashboard background */
.stApp {
    background-color: #101827;
    color: #e5e7eb;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #172235;
}

/* Headings */
h1, h2, h3 {
    color: #7dd3fc !important;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #1b293d;
    border: 1px solid #334155;
    border-radius: 12px;
}

/* Buttons */
.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: 1px solid #7dd3fc;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea {
    background-color: #1b293d;
    color: white;
}
/* Sidebar navigation text */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div {
    color: #e5e7eb !important;
}

/* Sidebar selectbox */
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #ffffff !important;
}

/* Sidebar selectbox background */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #24344d !important;
}
/* Ground Truth and Final Prediction result cards */
[data-testid="stVerticalBlockBorderWrapper"] p,
[data-testid="stVerticalBlockBorderWrapper"] div,
[data-testid="stVerticalBlockBorderWrapper"] span {
    color: #f1f5f9 !important;
}

/* Result text */
[data-testid="stMarkdownContainer"] p {
    color: #f1f5f9 !important;
}

/* Strong labels */
[data-testid="stMarkdownContainer"] strong {
    color: #7dd3fc !important;
}
/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 8px;
}

/* Table text */
[data-testid="stDataFrame"] * {
    color: #e5e7eb !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #1b293d;
    border: 1px solid #334155;
    border-radius: 8px;
}

[data-testid="stExpander"] summary {
    color: #7dd3fc !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #7dd3fc !important;
}

/* Dividers */
hr {
    border-color: #334155;
}
</style>
""", unsafe_allow_html=True)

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
        "Live Debate",
        "Human Challenger",
        "AI Leaderboard",
        "AI Agent Battle Arena",
        "Experiment Comparison",
        "Debate Inspector",
        "Consensus Analysis",
        "Memory Inspector",
	    "Failure Analysis",
        "Debate Impact",
	"Ask Debate Logs"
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
                            reasoning = agent.get("Reasoning", "")

                            if reasoning and reasoning.strip():
                                st.text(reasoning)
                            else:
                                st.info("No reasoning was recorded for this agent.")
                st.divider()

                if st.button(
                    "Explain Failure",
                    key=f"explain_failure_{experiment_name}_{failure['Question ID']}"
                ):
                    with st.spinner("Analyzing debate trace..."):
                        try:
                            explanation = explain_failure(failure)
                            st.markdown("### AI Failure Explanation")
                            st.markdown(explanation)
                        except Exception as error:
                            st.error(f"Could not explain failure: {error}")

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


# --------------------------------------------------
# ASK DEBATE LOGS (RAG)
# --------------------------------------------------

elif page == "Ask Debate Logs":

    st.header("Ask the Debate Logs")
    st.caption(
        "Ask questions about historical MAD experiments "
        "and receive evidence-backed answers with citations."
    )

    question = st.text_area(
        "Enter your research question:",
        placeholder="Why did objective masking fail?",
        height=100,
    )

    if st.button("Ask DebateGuard", type="primary"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Searching debate logs and generating an answer..."):
                try:
                    answer = ask_debate_logs(question)
                    st.subheader("Research Answer")
                    st.markdown(answer)

                except Exception as error:
                    st.error(f"Could not generate an answer: {error}")


# --------------------------------------------------
# LIVE DEBATE
# --------------------------------------------------

elif page == "Live Debate":

    st.header("Live Debate Arena")
    st.caption(
        "Challenge three specialized AI agents and observe "
        "how subjective memory masking changes their debate."
    )

    st.subheader("Voice Challenge")

    st.caption("Record your challenge using your microphone.")

    audio_bytes = audio_recorder(
        text="Click to record",
        recording_color="#e74c3c",
        neutral_color="#6c757d",
        pause_threshold=2.0,
        sample_rate=16000,
    )

    if audio_bytes:
        if st.button("Transcribe Voice"):
            with st.spinner("Converting speech to text..."):
                try:
                    transcript = transcribe_audio(audio_bytes)
                    st.session_state["voice_transcript"] = transcript
                    st.success("Transcription completed!")
                except Exception as error:
                    st.error(f"Transcription failed: {error}")

    if "voice_transcript" in st.session_state:
        st.text_area(
            "Transcribed Challenge",
            value=st.session_state["voice_transcript"],
            height=100,
        )

    question = st.text_area(
        "Judge's Question",
        value=st.session_state.get("voice_transcript", ""),
        placeholder="Enter a question or record your voice above...",
        height=120,
    )

    rounds = st.selectbox(
        "Number of Debate Rounds",
        [2, 3],
        index=0,
    )

    if st.button("Start Live Debate", type="primary"):
        st.session_state["debate_evaluations"] = {}

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            try:
                with st.spinner(
                    "The three agents are debating. Please wait..."
                ):
                    st.session_state["debate_log"] = run_debate(
                        question,
                        rounds=int(rounds),
                    )
                    try:
                        saved_path = save_debate(st.session_state["debate_log"])
                        st.success(f"Debate saved successfully: {saved_path.name}")
                    except Exception as save_error:
                        st.warning(f"Debate completed, but saving failed: {save_error}")

                    try:
                        with st.spinner("Evaluating AI agent performance..."):
                            evaluations = evaluate_debate(
                                st.session_state["debate_log"]
                            )

                            leaderboard = update_leaderboard(evaluations)

                            st.session_state["debate_evaluations"] = evaluations
                            st.session_state["leaderboard"] = leaderboard

                    except Exception as error:
                        st.session_state["debate_evaluations"] = {}

                        if "429" in str(error) or "rate_limit_exceeded" in str(error):
                            st.warning(
                                "Debate completed successfully, but leaderboard "
                                "evaluation was skipped because the Groq API limit "
                                "was reached."
                            )
                        else:
                            st.warning(f"Debate completed, but evaluation failed: {error}")

                st.success("Debate completed!")
                st.subheader("Agent Performance Evaluation")

                evaluations = st.session_state.get("debate_evaluations", {})

                for agent_name, result in evaluations.items():
                    with st.expander(f"{agent_name} — Trust Score: {result['trust_score']}/100"):
                        st.write(f"**Evidence:** {result['evidence']}/10")
                        st.write(f"**Reasoning:** {result['reasoning']}/10")
                        st.write(f"**Role Performance:** {result['role_performance']}/10")
                        st.write(f"**Consistency:** {result['consistency']}/10")
                        st.write(f"**Explanation:** {result['explanation']}")


            except Exception as error:
                error_message = str(error)

                if "429" in error_message or "rate_limit_exceeded" in error_message:
                    st.error(
                        "Groq API daily request limit reached. "
                        "Your debate could not start. Please try again "
                        "after your quota resets."
                    )
                else:
                    st.error(f"Live Debate failed: {error_message}")


          # Load previously saved debates from disk.
    st.divider()
    st.subheader("Saved Debate History")

    debate_folder = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "live_debates"
    )

    saved_files = sorted(
        debate_folder.glob("*.json"),
        key=lambda file: file.stat().st_mtime,
        reverse=True,
    )

    if saved_files:
        selected_file = st.selectbox(
            "Select a previous debate",
            saved_files,
            format_func=lambda file: file.stem,
        )

        if st.button("Load Selected Debate"):
            try:
                with open(selected_file, "r", encoding="utf-8") as file:
                    loaded_debate = json.load(file)

                st.session_state["debate_log"] = loaded_debate
                st.success("Previous debate loaded successfully!")

            except Exception as error:
                st.error(f"Could not load debate: {error}")
    else:
        st.info("No saved debates found.")

    debate_log = st.session_state.get("debate_log")
    if debate_log:

        st.subheader("Debate Question")
        st.write(debate_log["question"])

        for round_data in debate_log["rounds"]:

            st.divider()
            st.subheader(f"Round {round_data['round']}")

            for agent_data in round_data["agents"]:

                with st.expander(agent_data["agent"], expanded=True):

                    st.markdown(agent_data["response"])

                    if st.button(
                        f"Listen to {agent_data['agent']}",
                        key=f"listen_{round_data['round']}_{agent_data['agent']}",
                    ):
                        try:
                            with st.spinner("Generating agent speech..."):
                                audio_data = generate_speech(
                                    agent_data["response"]
                                )

                                st.audio(
                                            io.BytesIO(audio_data),
                                            format="audio/wav",
                                        )

                        except Exception as error:
                            st.error(f"Audio generation failed: {error}")

            # Display masking decisions after this round.
            masking_record = next(
                (
                    item
                    for item in debate_log["masking_history"]
                    if item["after_round"] == round_data["round"]
                ),
                None,
            )

            if masking_record:

                st.subheader("Subjective Memory Masking")

                st.caption(
                    "Each agent independently decides which "
                    "previous arguments to retain."
                )

                for agent_name, decision in masking_record["decisions"].items():

                    with st.expander(
                        f"{agent_name} — Memory Decisions",
                        expanded=True,
                    ):

                        col1, col2 = st.columns(2)

                        with col1:
                            st.markdown("**Kept Memories**")

                            if decision["kept"]:
                                for memory in decision["kept"]:
                                    st.success(memory["argument"])
                                    st.caption("Reason: " + memory["reason"])
                            else:
                                st.write("No memories retained.")

                        with col2:
                            st.markdown("**Dropped Memories**")

                            if decision["dropped"]:
                                for memory in decision["dropped"]:
                                    st.error(memory["argument"])
                                    st.caption("Reason: " + memory["reason"])
                            else:
                                st.write("No memories dropped.")


# --------------------------------------------------
# HUMAN CHALLENGER
# --------------------------------------------------

elif page == "Human Challenger":

    st.header("Human Challenger Arena")

    st.caption(
        "Challenge the three AI agents with your own counterargument "
        "and see how each agent responds."
    )

    debate_log = st.session_state.get("debate_log")

    if not debate_log:
        st.warning("Please complete a Live Debate before starting a Human Challenge.")

    else:
        st.subheader("Original Debate Question")
        st.write(debate_log["question"])

        human_argument = st.text_area(
            "Your Counterargument",
            placeholder="Enter your objection, alternative reasoning, or evidence...",
            height=150,
            key="human_counterargument",
        )

        if st.button("Submit Human Challenge", type="primary"):

            if not human_argument.strip():
                st.warning("Please enter your counterargument.")

            else:
                try:
                    with st.spinner(
                        "The three agents are evaluating your challenge..."
                    ):
                        challenge_result = run_human_challenge(
                            debate_log["question"],
                            human_argument,
                            debate_log,
                        )

                        st.session_state["human_challenge_result"] = challenge_result

                    st.success("Human Challenge completed!")

                except Exception as error:
                    st.error(f"Human Challenge failed: {error}")

        challenge_result = st.session_state.get("human_challenge_result")

        if challenge_result:

            st.divider()
            st.subheader("Your Counterargument")
            st.write(challenge_result["human_argument"])

            st.subheader("Agent Responses")

            for agent_name, response in challenge_result["responses"].items():

                with st.expander(agent_name, expanded=True):
                    st.markdown(response)

                st.divider()
        st.header("Group Challenge Arena")

        st.caption(
            "Invite multiple participants to challenge the three AI agents."
        )

        if "group_participants" not in st.session_state:
            st.session_state["group_participants"] = [
                {"name": "", "argument": ""}
            ]

        if st.button("Add Participant"):
            st.session_state["group_participants"].append(
                {"name": "", "argument": ""}
            )

        for index, participant in enumerate(
            st.session_state["group_participants"]
        ):
            st.subheader(f"Participant {index + 1}")

            participant["name"] = st.text_input(
                "Participant Name",
                value=participant["name"],
                key=f"group_name_{index}",
            )

            participant["argument"] = st.text_area(
                "Counterargument",
                value=participant["argument"],
                key=f"group_argument_{index}",
            )

        if st.button("Submit Group Challenge", type="primary"):

            valid_participants = [
                p for p in st.session_state["group_participants"]
                if p["name"].strip() and p["argument"].strip()
            ]

            if not valid_participants:
                st.warning("Enter at least one participant name and argument.")

            else:
                st.session_state["group_challenge_pending"] = True
                st.session_state["group_challenge_participants"] = (
                    valid_participants
                )

        if st.session_state.get("group_challenge_pending"):

            st.success("Group arguments collected. Ready for AI evaluation.")

            if st.button("Evaluate Group Arguments", type="primary"):

                debate_log = st.session_state.get("debate_log")

                if not debate_log:
                    st.warning("Load or complete a Live Debate first.")

                else:
                    try:
                        with st.spinner("AI agents are evaluating the arguments..."):

                            result = run_group_challenge(
                                debate_log["question"],
                                st.session_state["group_challenge_participants"],
                                debate_log,
                            )

                            st.session_state["group_challenge_result"] = result
                            st.session_state["group_challenge_pending"] = False

                    except Exception as error:
                        st.error(f"Group Challenge failed: {error}")

        group_result = st.session_state.get("group_challenge_result")

        if group_result:

            st.subheader("AI Agent Responses")

            for agent_name, response in group_result["responses"].items():

                with st.expander(agent_name, expanded=True):
                    st.markdown(response)

elif page == "AI Leaderboard":

    st.header("🏆 AI Agent Leaderboard")

    rankings = get_rankings()
    st.subheader("Performance Comparison")

    comparison_data = []

    for agent in rankings:
        history = agent.get("history", [])

        if history:
            comparison_data.append({
                "Agent": agent["agent"],
                "Trust Score": agent["trust_score"],
            })

    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)

        st.bar_chart(
            comparison_df,
            x="Agent",
            y="Trust Score",
        )
    else:
        st.info("Complete a Live Debate to generate performance data.")

    st.write(
        "Compare AI agents based on their debate performance, "
        "trust scores, experience points, and achievements."
    )

    for agent in rankings:

        st.divider()

        st.subheader(
            f"#{agent['rank']} — {agent['agent']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Trust Score",
            f"{agent['trust_score']}/100"
        )

        col2.metric(
            "XP",
            agent["xp"]
        )

        col3.metric(
            "Debates",
            agent["debates"]
        )

        st.write("**Achievement Badges**")

        if agent["badges"]:
            for badge in agent["badges"]:
                st.write(f"🏅 {badge}")
        else:
            st.caption("No badges earned yet.")


elif page == "AI Agent Battle Arena":

    st.header("AI AGENT BATTLE ARENA")
    st.caption("Three AI heroes. Three different abilities. One test of trust.")

    col1, col2, col3 = st.columns(3)

    heroes = [
        {
            "name": "STRATEGIST",
            "color": "#55aaff",
            "image": str(Path(__file__).resolve().parent / "static" / "heroes" / "assets" / "characters" / "spear-knight.png"),
            "ability": "KNOWLEDGE STRIKE",
            "description": "Builds solutions and supports claims with evidence."
        },
        {
            "name": "SCEPTIC",
            "color": "#ff6262",
            "image": str(Path(__file__).resolve().parent / "static" / "heroes" / "assets" / "characters" / "dark-templar.png"),
            "ability": "WEAKNESS DETECTOR",
            "description": "Finds contradictions and challenges weak arguments."
        },
        {
            "name": "VERIFIER",
            "color": "#55dd99",
            "image": str(Path(__file__).resolve().parent / "static" / "heroes" / "assets" / "characters" / "light-priestess.png"),
            "ability": "TRUTH SHIELD",
            "description": "Checks facts, calculations and unsupported claims."
        }
    ]
    for col, hero in zip([col1, col2, col3], heroes):
        with col:
            with st.container(border=True):
                st.markdown(
                    f"<h3 style='text-align:center; color:{hero['color']};'>{hero['name']}</h3>",
                    unsafe_allow_html=True
                )

                image_url = "http://localhost:8000/" + Path(hero["image"]).name

                st.markdown(
                    f"""
                    <div style="text-align:center;">
                        <img src="{image_url}" width="200">
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<div style='text-align:center;'><b>{hero['ability']}</b></div>",
                    unsafe_allow_html=True
                )

                st.caption(hero["description"])
    st.subheader("ENTER THE BATTLE")


    question = st.text_area(
        "Judge's Question",
        placeholder="Example: Should artificial intelligence be allowed to make important decisions without human supervision?",
        key="arena_question",
    )

    rounds = st.selectbox(
        "Battle Rounds",
        [2, 3],
        index=1,
        key="arena_rounds",
    )

    if st.button("START KNOWLEDGE BATTLE", type="primary"):
        if not question.strip():
            st.warning("Enter a question before starting the battle.")

        else:
            try:
                with st.spinner("The three heroes are entering the arena..."):
                    battle_log = run_debate(
                        question,
                        rounds=int(rounds),
                    )

                st.session_state["arena_battle_log"] = battle_log
                try:
                    saved_path = save_debate(battle_log)
                    st.success(f"Battle saved successfully: {saved_path.name}")
                except Exception as save_error:
                    st.warning(f"Battle completed, but saving failed: {save_error}")
                st.success("Battle completed!")
                try:
                    with st.spinner("Evaluating the heroes..."):
                        evaluations = evaluate_debate(battle_log)
                        leaderboard = update_leaderboard(evaluations)

                        st.session_state["arena_evaluations"] = evaluations
                        st.session_state["leaderboard"] = leaderboard

                except Exception as error:
                    st.session_state["arena_evaluations"] = {}

                    if "429" in str(error) or "rate_limit_exceeded" in str(error):
                        st.warning(
                            "Battle completed, but trust evaluation was "
                            "skipped because the Groq API quota is exhausted."
                        )
                    else:
                        st.warning(f"Trust evaluation failed: {error}")


            except Exception as error:
                st.error(f"Battle failed: {error}")


    battle_log = st.session_state.get("arena_battle_log")

    if battle_log:
        st.divider()
        st.subheader("BATTLE IN PROGRESS")

        st.write("**Judge's Question:**", battle_log["question"])

        for round_data in battle_log["rounds"]:
            st.markdown(f"### ROUND {round_data['round']}")

            for agent_data in round_data["agents"]:
                agent_name = agent_data["agent"]

                with st.expander(agent_name, expanded=True):
                    st.write(agent_data["response"])

        st.divider()
        st.subheader("SUBJECTIVE MEMORY MASKING")

        for masking_round in battle_log.get("masking_history", []):
            st.markdown(
                f"**After Round {masking_round['after_round']}**"
            )

            for agent_name, decision in masking_round["decisions"].items():
                with st.expander(f"{agent_name} — Memory Decisions"):
                    st.write("**Kept Memories**")
                    st.json(decision.get("kept", []))

                    st.write("**Dropped Memories**")
                    st.json(decision.get("dropped", []))
