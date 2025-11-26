from typing import Literal

import gradio as gr
import pandas as pd

from ways import (
    chunk_dataframe,
    build_statistical_prompt,
    summarize_fault_candidates,
)
from llm_feeding import init_groq_from_env, call_llm_with_prompt
from time_llm_fault_detection import (
    convert_timeseries_to_text,
    call_llm_for_fault_detection,
)


"""
Gradio app to upload a CSV and feed it to an LLM using different strategies:

  1) Chunk text only      – send raw rows (first 100) as text.
  2) Statistical summary  – send only the stats summary.
  3) REprograaming        – sequential narrative with step-by-step changes.
"""


# Initialize Groq client once when the app starts
_groq_initialized = False


def ensure_groq():
    global _groq_initialized
    if not _groq_initialized:
        init_groq_from_env()
        _groq_initialized = True


def build_chunk_text(df: pd.DataFrame, max_rows: int = 100) -> str:
    """
    Turn first `max_rows` rows into a human-readable text block
    for the LLM (raw row-wise view).
    """
    if df.empty:
        return "No data rows."

    # Only take first chunk
    chunk = df.iloc[:max_rows]
    lines = ["First rows of the sensor data (as raw table):"]
    lines.append(chunk.to_csv(index=False))
    return "\n".join(lines)


def route_llm(
    df: pd.DataFrame,
    mode: Literal["Chunk text", "Statistical", "REprograaming"],
    model_name: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Core function used by Gradio:
      - builds the right prompts depending on `mode`
      - calls the LLM (via Groq)
      - returns the model's answer as a string
    """
    ensure_groq()

    # Always use first 100 rows as a window, for consistency
    chunks = chunk_dataframe(df, chunk_size=100)
    if not chunks:
        return "Uploaded CSV has no rows."
    first_chunk = chunks[0]

    # Prepare pieces for modes that need them
    chunk_text = build_chunk_text(first_chunk)
    stat_prompt = build_statistical_prompt(first_chunk)
    fault_summary = summarize_fault_candidates(first_chunk)

    # Build the final user prompt according to selected mode
    if mode == "Chunk text":
        user_block = (
            "You are an expert data scientist analyzing human activity sensor data.\n"
            "Below is a 100-row window from a CSV file. Based ONLY on the raw values,\n"
            "answer in at most 6 sentences, strictly following this structure:\n"
            "1) Overall verdict: Normal / Slightly abnormal / Clearly abnormal.\n"
            "2) Suspicious axes or time periods (if any) and short reason.\n"
            "3) Final fault risk score as a single integer from 1 to 10.\n"
            "4) List the potential fault rows explicitly as row indices and/or timestamps, "
            "and give ONE short reason for each (e.g. spike, jump, missing value).\n\n"
            f"{chunk_text}\n\n"
            "Rule-based candidate fault rows (|z| > 3 on any axis):\n"
            f"{fault_summary}"
        )
    elif mode == "Statistical":
        user_block = (
            "You are an expert data scientist analyzing human activity sensor data.\n"
            "You are given only statistical summaries (mean, std, min, max) for a\n"
            "100-row window, plus trend (first-half vs second-half), spike counts "
            "(>2σ, >3σ) and missing-value percentages.\n"
            "Use the following rules when judging risk:\n"
            "- If spikes_>3std >= 3 on any axis OR total missing > 10%, risk must be 8–10.\n"
            "- If spikes_>2std between 1 and 2 on any axis OR missing between 5–10%, risk 5–7.\n"
            "- If no spikes_>2std and missing < 5%, risk 1–4.\n\n"
            "Based on these stats and rules, answer in at most 6 sentences:\n"
            "1) Overall verdict: Normal / Slightly abnormal / Clearly abnormal.\n"
            "2) Suspicious axes (if any) and short reason.\n"
            "3) Final fault risk score as a single integer from 1 to 10.\n"
            "4) List the potential fault rows explicitly as row indices and/or timestamps, "
            "and for EACH give a short explanation using the spike/missing information.\n\n"
            f"{stat_prompt}\n\n"
            "Rule-based candidate fault rows (|z| > 3 on any axis):\n"
            f"{fault_summary}"
        )
    else:  # "REprograaming"
        # Use the Time-LLM style sequential narrative + dedicated fault detector
        # We explicitly pass the three sensor axes used in the assignment.
        timeseries_text = convert_timeseries_to_text(
            first_chunk,
            sensor_cols=["Axis1 velocity", "Axis2 velocity", "Axis3 velocity"],
            max_rows=100,
        )
        return call_llm_for_fault_detection(timeseries_text, model=model_name)

    # For "Chunk text" and "Statistical" modes we reach here with a user_block
    return call_llm_with_prompt(user_block, model=model_name)


def gradio_interface(csv_file, mode):
    if csv_file is None:
        return "Please upload a CSV file first."

    # Gradio gives a tempfile-like object; use its name
    df = pd.read_csv(csv_file.name)

    return route_llm(df, mode)


demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.File(label="Upload CSV file"),
        gr.Radio(
            choices=["Chunk text", "Statistical", "REprograaming"],
            value="REprograaming",
            label="Way to feed the data to the LLM",
        ),
    ],
    outputs=gr.Textbox(
        label="LLM analysis / prediction",
        lines=15,
    ),
    title="Sensor Data → LLM Analyzer",
    description=(
        "Upload a CSV with columns like time, Axis1 velocity, Axis2 velocity, "
        "Axis3 velocity. Choose how to feed the data to the LLM: raw rows, "
        "statistical summaries, embeddings, or all combined."
    ),
)


if __name__ == "__main__":
    demo.launch()


