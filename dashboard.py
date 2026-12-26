import warnings
warnings.filterwarnings("ignore")
import os
import streamlit as st
import pandas as pd

st.set_page_config(page_title="LoL Live Match Prediction Dashboard", layout="wide")
st.title("🎮 Real-Time LoL Match Outcome Analytics (Kafka + Spark MLlib)")

@st.fragment(run_every="5s")
def live_panel():
    if not os.path.exists("output_predictions") or len(os.listdir("output_predictions")) == 0:
        st.info("⏳ Waiting for the first prediction data from Spark Streaming... Make sure the Producer and Streaming applications are running.")
        return

    try:
        df = pd.read_parquet("output_predictions")
    except Exception:
        st.warning("The data file is being updated and will load on the next refresh...")
        return

    if df.empty:
        st.info("No processed match records are available yet.")
        return

    # 1. Top summary metrics
    col1, col2, col3, col4 = st.columns(4)
    total_matches = len(df)
    blue_pred_wins = int(df["predicted_win"].sum())
    live_accuracy = (df["actual_win"] == df["predicted_win"]).mean() * 100
    avg_win_prob = df["blue_win_prob"].mean() * 100

    col1.metric("Processed Live Matches", f"{total_matches}")
    col2.metric("Blue Team Win Predictions", f"{blue_pred_wins}")
    col3.metric("Live Prediction Accuracy", f"%{live_accuracy:.1f}")
    col4.metric("Avg. Blue Win Probability", f"%{avg_win_prob:.1f}")

    st.divider()

    # 2. Charts (time series and gold difference)
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("📈 Blue Team Win Probability for Recent Matches")
        recent_df = df.tail(30).reset_index(drop=True)
        st.line_chart(recent_df["blue_win_prob"])

    with chart_col2:
        st.subheader("💰 10-Minute Gold Difference (Blue Gold Diff)")
        st.bar_chart(recent_df["blueGoldDiff"])

    # 3. Live prediction table and key alerts
    st.subheader("⚡ Latest Match Predictions (Last 10 Records)")
    display_df = df[["event_time", "gameId", "blueGoldDiff", "blueKills", "redKills", "blue_win_prob", "predicted_win", "actual_win"]].tail(10).iloc[::-1]
    st.dataframe(display_df, use_container_width=True)

live_panel()