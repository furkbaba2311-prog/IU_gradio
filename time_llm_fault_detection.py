"""
Time-LLM Approach: Reprogramming LLM for Time Series Fault Detection

Based on: Time-LLM: Time Series Forecasting by Reprogramming Large Language Models
(arXiv:2310.01728)

KEY INSIGHT - How "Reprogramming" Works:

We're NOT just sending numbers to the LLM. We're REPROGRAMMING it by:

1. STRUCTURE: Converting numbers → sequential text narrative
   Example: "Step 1: Axis1=0.5 | Step 2: Axis1=0.6 (+0.1) | Step 3: Axis1=3.5 (+2.9)"
   
2. CONTEXT: Adding relationship information (changes, trends)
   - Shows how values CHANGE between steps
   - LLM learns: "normal is ~0.5, then suddenly jumps to 3.5 = FAULT"
   
3. PATTERN LEARNING: LLM reads sequentially and learns:
   - What's normal (repeated patterns)
   - What's abnormal (deviations from pattern)
   - Temporal relationships (what comes before/after)

4. PROMPT ENGINEERING: Instructions guide LLM to think sequentially
   - "Read step by step"
   - "Notice changes between steps"
   - "Learn the pattern"

The difference from just sending numbers:
- Raw numbers: [0.5, 0.6, 3.5] → LLM sees isolated values
- Time-LLM: "Step 1: 0.5 | Step 2: 0.6 (+0.1) | Step 3: 3.5 (+2.9)" 
            → LLM sees SEQUENCE with RELATIONSHIPS and learns PATTERNS
"""

import os
import pandas as pd
from dotenv import load_dotenv
from groq import Client


# Paths / defaults (optional, used only in local __main__ demo)
script_dir = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(script_dir, "Sample sensor data.csv")
sensor_cols = ["Axis1 velocity", "Axis2 velocity", "Axis3 velocity"]


def convert_timeseries_to_text(df: pd.DataFrame, sensor_cols: list, max_rows: int = 50) -> str:
    """
    Convert time series data to text sequence format (Time-LLM approach).
    
    Key insight: We're not just sending numbers - we're REPROGRAMMING the LLM
    by structuring the data as a sequential narrative with context.
    
    The "reprogramming" happens through:
    1. Sequential structure (temporal ordering)
    2. Pattern description (what each value means in context)
    3. Relationship mapping (how values relate to each other)
    """
    chunk = df.head(max_rows)
    
    # Build sequential narrative with pattern context
    lines = []
    lines.append("SENSOR READING SEQUENCE (read step by step, chronologically):")
    lines.append("")
    
    prev_values = {}
    for idx, row in chunk.iterrows():
        time_val = row.get("time", f"t{idx}")
        
        # Get current values
        current_values = {}
        for col in sensor_cols:
            val = row.get(col, None)
            if pd.notna(val):
                current_values[col] = float(val)
            else:
                current_values[col] = None
        
        # Build description with change indicators
        desc_parts = []
        for col in sensor_cols:
            val = current_values[col]
            if val is None:
                desc_parts.append(f"{col}: MISSING")
            else:
                # Show change from previous (if available)
                if col in prev_values and prev_values[col] is not None:
                    change = val - prev_values[col]
                    change_str = f"(+{change:.4f})" if change >= 0 else f"({change:.4f})"
                    desc_parts.append(f"{col}: {val:.4f} {change_str}")
                else:
                    desc_parts.append(f"{col}: {val:.4f}")
        
        lines.append(f"Step {idx+1} [{time_val}]: {' | '.join(desc_parts)}")
        prev_values = current_values.copy()
    
    return "\n".join(lines)


def call_llm_for_fault_detection(timeseries_text: str, model: str = "llama-3.3-70b-versatile") -> str:
    """
    Call LLM with time series text sequence for fault detection.
    
    REPROGRAMMING APPROACH (Time-LLM):
    We're not just asking the LLM to analyze numbers - we're reprogramming it
    to think about the sequence as a time series by:
    
    1. Providing sequential context (step-by-step reading)
    2. Showing relationships (changes between steps)
    3. Using pattern language (what patterns mean in time series context)
    4. Asking for time-series-specific analysis (trends, anomalies, sequences)
    
    The LLM learns patterns through the sequential structure, not just raw numbers.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in environment")
    
    client = Client(api_key=api_key)
    
    # REPROGRAMMING: System message that frames the task as time series analysis
    system_msg = (
        "You are analyzing a TIME SERIES sequence. "
        "Read the data step-by-step, chronologically. "
        "Pay attention to: (1) trends over time, (2) sudden changes between steps, "
        "(3) patterns that repeat, (4) values that deviate from the sequence pattern. "
        "Think of this as a story unfolding over time, not just isolated numbers."
    )
    
    # REPROGRAMMING: Prompt template that guides LLM to think sequentially
    user_prompt = (
        "You are reading a TIME SERIES sequence of sensor readings. "
        "Read it STEP BY STEP, chronologically, and learn the pattern.\n\n"
        "INSTRUCTIONS FOR READING:\n"
        "- Read each step in order (Step 1, Step 2, Step 3...)\n"
        "- Notice how values CHANGE from one step to the next\n"
        "- Identify the NORMAL PATTERN (what values usually are)\n"
        "- Detect DEVIATIONS from this pattern (faults/anomalies)\n\n"
        "SENSOR SEQUENCE:\n"
        f"{timeseries_text}\n\n"
        "Now analyze this sequence and provide:\n"
        "1) What is the NORMAL PATTERN you observed? (describe typical values)\n"
        "2) Which STEPS show DEVIATIONS from this pattern? (list step numbers)\n"
        "3) What TYPE of fault? (sudden jump, gradual drift, spike, etc.)\n"
        "4) Which sensor AXES are affected?\n"
        "5) Fault risk score (1-10)\n"
        "6) Explain the PATTERN you learned from reading the sequence\n"
    )
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=500,
    )
    
    return response.choices[0].message.content.strip()


def main():
    """Main function: Time-LLM fault detection."""
    print("=" * 70)
    print("Time-LLM Approach: Time Series Fault Detection")
    print("=" * 70)
    print()
    
    if not os.path.exists(DEFAULT_CSV):
        print("No default 'Sample sensor data.csv' found; main() demo skipped.")
        return

    df = pd.read_csv(DEFAULT_CSV)

    # Convert time series to text sequence
    print("Converting time series to text sequence format...")
    timeseries_text = convert_timeseries_to_text(df, sensor_cols, max_rows=50)
    print(f"Generated {len(timeseries_text)} characters of time series text")
    print()
    
    # Show sample of the text format
    print("Sample of time series text format:")
    print("-" * 70)
    print("\n".join(timeseries_text.split("\n")[:10]))
    print("...")
    print("-" * 70)
    print()
    
    # Call LLM for fault detection
    print("Calling LLM for fault detection (Time-LLM approach)...")
    print()
    result = call_llm_for_fault_detection(timeseries_text)
    
    print("=" * 70)
    print("LLM FAULT DETECTION RESULT")
    print("=" * 70)
    print(result)
    print()


if __name__ == "__main__":
    main()

