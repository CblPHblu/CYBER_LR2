import json
import csv
import requests


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5:0.5b"


def load_prompts(file_path: str) -> list[str]:
    """Load prompts from a JSON file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def generate_response(prompt: str) -> str:
    """Send a prompt to the Ollama server and return the model response."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    return data.get("response", "").strip()


def save_report(rows: list[dict], file_path: str) -> None:
    """Save inference results to a CSV report file."""
    with open(file_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["prompt", "response"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run inference for all prompts and save the results."""
    prompts = load_prompts("prompts.json")
    results = []

    for index, prompt in enumerate(prompts, start=1):
        print(f"[{index}/10] Prompt: {prompt}")
        answer = generate_response(prompt)
        print(f"Response: {answer[:120]}...\n")

        results.append({
            "prompt": prompt,
            "response": answer
        })

    save_report(results, "inference_report.csv")
    print("Done. Report saved to inference_report.csv")


if __name__ == "__main__":
    main()