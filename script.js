const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const letterEl = document.getElementById("letter");
const bufferEl = document.getElementById("buffer");
const sentenceEl = document.getElementById("sentence");

let lastSpoken = "";

// 🎥 Camera
navigator.mediaDevices.getUserMedia({ video: true })
.then(stream => video.srcObject = stream);

// 🔊 Browser Speech
function speak(text) {
    if (text && text !== lastSpoken) {
        const utter = new SpeechSynthesisUtterance(text);
        speechSynthesis.speak(utter);
        lastSpoken = text;
    }
}

function sendFrame() {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const image = canvas.toDataURL("image/jpeg");

    fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: image })
    })
    .then(res => res.json())
    .then(data => {
        letterEl.innerText = data.letter || "";
        bufferEl.innerText = data.buffer || "";
        sentenceEl.innerText = data.sentence || "";

        // 🔊 Speak sentence
        speak(data.sentence);
    });
}

setInterval(sendFrame, 200);

// Clear
function clearBuffer() {
    fetch("/clear", { method: "POST" });
    bufferEl.innerText = "";
    sentenceEl.innerText = "";
    lastSpoken = "";
}