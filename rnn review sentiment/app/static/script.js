
async function analyzeSentiment() {

    const review = document
        .getElementById("review")
        .value.trim();

    const result = document.getElementById("result");

    if (!review) {
        result.innerHTML = "Please enter a review.";
        return;
    }

    result.innerHTML = "Analyzing review...";

    try {

        const response = await fetch("/predict", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                review: review
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        const cssClass = data.sentiment === "Positive"
            ? "positive"
            : "negative";

        result.innerHTML = `
            <h3 class="${cssClass}">
                ${data.sentiment} Review
            </h3>

            <p>
                Confidence: ${data.confidence}%
            </p>

            <p>
                Positive: ${data.positive_probability}%
            </p>

            <p>
                Negative: ${data.negative_probability}%
            </p>
        `;

    } catch (error) {

        result.textContent = error.message;

    }
}
