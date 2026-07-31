import os
import time
from outreach_agent import OutreachAgent

def run_demo():
    agent = OutreachAgent()
    
    queries = [
        "Who are the top 20 outreach priorities in the Midwest this window?",
        "Why is employee 10057 predicted to enroll?",
        "What's wrong with employee 16900?",
        "What's wrong with employee 10311?",
        "Predict enrollment probability for employee 12345",
        "Can you run a prediction for employee 10057 using their legacy_propensity_score?",
        "Lookup region profile for Northeast"
    ]
    
    output = []
    output.append("# Outreach Assistant Agent - Demo Transcript\n")
    output.append("This document shows the execution transcripts of 7 demonstration queries run against the Outreach Assistant agent.\n")
    
    for idx, q in enumerate(queries, 1):
        output.append(f"## Query {idx}: \"{q}\"")
        output.append("```")
        output.append(f"Command: {q}")
        output.append("```")
        output.append("\n**Agent Response:**\n")
        response = agent.handle_query(q)
        output.append(response)
        output.append("\n" + "="*80 + "\n")
        
        # Added to respect the Gemini API free tier rate limit (5 RPM)
        print(f"Processed query {idx}. Waiting 15 seconds to respect free-tier rate limits...")
        time.sleep(15)
        
    transcript_content = "\n".join(output)
    print(transcript_content)
    
    # Save transcript to reports folder
    os.makedirs("reports", exist_ok=True)
    with open("reports/agent_demo_transcript.md", "w") as f:
        f.write(transcript_content)
    print("\nSaved transcript to reports/agent_demo_transcript.md")

if __name__ == "__main__":
    run_demo()