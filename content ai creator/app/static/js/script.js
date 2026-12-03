
const form = document.getElementById("contentForm");

const generateBtn = document.getElementById("generateBtn");

const result = document.getElementById("result");

const copyBtn = document.getElementById("copyBtn");

const clearBtn = document.getElementById("clearBtn");


form.addEventListener("submit", async function(event) {

    event.preventDefault();

    const topic = document.getElementById("topic").value.trim();

    const contentType = document.getElementById("contentType").value;

    const tone = document.getElementById("tone").value;

    const length = document.getElementById("length").value;


    if (!topic) {
        alert("Please enter a topic!");
        return;
    }


    generateBtn.disabled = true;

    generateBtn.textContent = "Generating...";

    result.textContent = "AI is generating your content. Please wait...";


    try {

        const response = await fetch("/api/generate", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                topic: topic,

                content_type: contentType,

                tone: tone,

                length: length

            })

        });


        const data = await response.json();


        if (!response.ok) {
            throw new Error(data.error || "Generation failed");
        }


        result.textContent = data.content;


    } catch(error) {

        result.textContent = "Error: " + error.message;

    } finally {

        generateBtn.disabled = false;

        generateBtn.textContent = "✨ Generate Content";

    }

});


// Copy generated content

copyBtn.addEventListener("click", async function() {

    const content = result.innerText;

    if (!content.trim() || content.includes("Your generated content")) {
        alert("No content to copy!");
        return;
    }

    try {
        await navigator.clipboard.writeText(content);
        alert("Content copied successfully!");
    } catch (error) {
        alert("Unable to copy content.");
    }

});


// Clear generated content

clearBtn.addEventListener("click", function() {

    result.innerHTML = "";

    const message = document.createElement("p");

    message.className = "placeholder";

    message.textContent = "Your generated content will appear here...";

    result.appendChild(message);

});
