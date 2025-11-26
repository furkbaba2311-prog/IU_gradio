import os

from dotenv import load_dotenv
from groq import Client

from ways import (
    data,
    chunk_dataframe,
    build_statistical_prompt,
    summarize_fault_candidates,
)

"""
Feed the sensor data into an LLM for prediction / analysis using Groq,
focusing on the Statistical + Trend Summary approach.

Steps:
  1) Load GROQ_API_KEY from .env using `load_dotenv()`.
  2) Chunk the data into 100-row windows.
  3) Build a statistical summary prompt for the LLM (window-level features).
  4) Call the LLM (Groq chat model) with this context.
"""


client: Client | None = None


def init_groq_from_env(env_var: str = "GROQ_API_KEY") -> None:
    """
    Load Groq API key from .env / environment and configure the global client.

    Make sure you have a `.env` file with e.g.:
        GROQ_API_KEY=your_groq_api_key
    or export the variable in your shell.
    """
    global client

    # Load .env (searches in current and parent dirs)
    load_dotenv()

    api_key = os.getenv(env_var)
    # Fallback to lowercase name if used in .env
    if not api_key:
        api_key = os.getenv("groq_api_key")
    if not api_key:
        raise RuntimeError(
            f"{env_var} (or 'groq_api_key') not found in environment / .env"
        )

    client = Client(api_key=api_key)


def _ensure_client() -> Client:
    """Return an initialized Groq client, creating it from env if needed."""
    global client
    if client is None:
        init_groq_from_env()
    assert client is not None  # for type checkers
    return client


def prepare_llm_inputs(df):
    """
    Use the helpers from `ways.py` to build:
      - chunks of 100 rows
      - a statistical summary prompt
    """
    # 1) Chunk data into 100-row windows
    chunks = chunk_dataframe(df, chunk_size=100)
    first_chunk = chunks[0]

    # 2) Build a statistical text summary for this chunk
    stat_prompt = build_statistical_prompt(first_chunk)
    fault_summary = summarize_fault_candidates(first_chunk)

    # We now focus on the statistical + trend summary + candidate faults
    return stat_prompt, fault_summary


def call_llm_with_prompt(prompt: str, model: str = "llama-3.3-70b-versatile") -> str:
    """
    Call a Groq chat model with an arbitrary user prompt.

    You can change `model` to any chat-capable Groq model you have access to.
    """
    groq_client = _ensure_client()

    system_msg = (
        "You are an expert data scientist analyzing multivariate time-series "
        "sensor data from human activity monitoring systems."
    )

    chat_completion = groq_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=400,
    )

    return chat_completion.choices[0].message.content.strip()


def call_llm_for_prediction(
    stat_prompt: str,
    fault_summary: str,
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Call a Groq chat model with the statistical summary, asking for a
    short, rule-aware, structured assessment.
    """
    user_msg = (
        "You are an expert data scientist analyzing human activity sensor data.\n"
        "You receive a statistical + trend summary of a 100-row time window "
        "from a multivariate sensor stream. The summary already includes per-axis "
        "mean, std, min, max, trend (first-half vs second-half), spike counts "
        "(>2σ and >3σ), and missing-value percentages.\n\n"
        "Use the following simple rules when judging risk:\n"
        "- If spikes_>3std >= 3 on any axis OR total missing > 10%, risk must be 8–10.\n"
        "- If spikes_>2std between 1 and 2 on any axis OR missing between 5–10%, risk 5–7.\n"
        "- If no spikes_>2std and missing < 5%, risk 1–4.\n\n"
        "Here is the statistical summary of one 100-row window of sensor data:\n\n"
        f"{stat_prompt}\n\n"
        "Here is a rule-based list of candidate fault rows using |z| > 3 on any axis:\n"
        f"{fault_summary}\n\n"
        "Using ONLY this summary and these rules, answer in at most 6 sentences, "
        "with the following structure:\n"
        "1) Overall verdict: Normal / Slightly abnormal / Clearly abnormal.\n"
        "2) Suspicious axes (if any) and short reason.\n"
        "3) Final fault risk score as a single integer from 1 to 10.\n"
        "4) List the most likely fault rows explicitly as row indices and/or timestamps.\n"
    )

    return call_llm_with_prompt(user_msg, model=model)


if __name__ == "__main__":
    # 1) Configure Groq from environment
    init_groq_from_env()

    # 2) Prepare inputs for the LLM
    stat_prompt, fault_summary = prepare_llm_inputs(data)

    # 3) Call the LLM and print its prediction / analysis
    print("Calling LLM for prediction / analysis...")
    answer = call_llm_for_prediction(stat_prompt, fault_summary)

    print("\n=== LLM RESPONSE ===\n")
    print(answer)


