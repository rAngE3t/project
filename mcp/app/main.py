from services.gemini import ask_gemini


if __name__ == "__main__":
    answer = ask_gemini(
        "Explain what a UAE tourist visa is in two sentences."
    )

    print(answer)