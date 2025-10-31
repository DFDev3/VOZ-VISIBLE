// static/js/app.js
let isRecording = false;
let pollHandle = null;

// DOM
const btn = document.getElementById("toggleButton");
const recordingBadge = document.getElementById("recordingBadge");
const translatedText = document.getElementById("translatedText");
const resultTime = document.getElementById("resultTime");
const logList = document.getElementById("logList");

function renderLog(items) {
  // items: [{word, time}, ...] newest last
  logList.innerHTML = "";
  items.forEach((it) => {
    const row = document.createElement("div");
    row.className = "log-item";
    row.innerHTML = `
      <span>${it.word}</span>
      <span style="font-size:.75rem;color:#6b7280">${it.time}</span>
    `;
    logList.appendChild(row);
  });
}

async function fetchPredictions() {
  try {
    const res = await fetch("/predict", { cache: "no-store" });
    const data = await res.json(); // array of {word, time}
    if (Array.isArray(data) && data.length) {
      const last = data[data.length - 1];
      translatedText.textContent = last.word;
      resultTime.textContent = `Translated ${last.time}`;
      renderLog(data);
    }
  } catch (e) {
    // swallow errors to avoid UI spam
    console.error("predict poll error", e);
  }
}

function startPolling() {
  if (pollHandle) return;
  pollHandle = setInterval(fetchPredictions, 600); // ~1.6 fps UI updates
}

function stopPolling() {
  if (pollHandle) {
    clearInterval(pollHandle);
    pollHandle = null;
  }
}

btn.addEventListener("click", () => {
  isRecording = !isRecording;
  if (isRecording) {
    btn.textContent = "Stop Translation";
    btn.className = "button button-stop";
    recordingBadge.classList.remove("hidden");
    startPolling();
  } else {
    btn.textContent = "Start Translation";
    btn.className = "button button-primary";
    recordingBadge.classList.add("hidden");
    stopPolling();
  }
});

// Start in idle, but begin polling so the UI updates as soon as the backend has words
startPolling();
