const fileInput = document.getElementById("fileInput");
const fileName = document.getElementById("fileName");
const detectBtn = document.getElementById("detectBtn");
const statusText = document.getElementById("status");
const resultBox = document.getElementById("resultBox");
const dropArea = document.getElementById("dropArea");
const explainInput = document.getElementById("explainInput");

const allowedExtensions = ["jpg", "jpeg", "png", "mp4", "avi", "mov"];

const colors = {
    REAL: "#16a34a",
    DEEPFAKE: "#dc2626",
    INCONCLUSIVE: "#d97706",
    INSUFFICIENT_EVIDENCE: "#b45309",
    NO_FACE: "#475569",
    INVALID_MEDIA: "#7c3aed"
};

fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
        fileName.textContent = fileInput.files[0].name;
        resultBox.classList.add("hidden");
        statusText.textContent = "";
    }
});

dropArea.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropArea.style.background = "#eaf4ff";
});

dropArea.addEventListener("dragleave", () => {
    dropArea.style.background = "white";
});

dropArea.addEventListener("drop", (event) => {
    event.preventDefault();
    dropArea.style.background = "white";
    const file = event.dataTransfer.files[0];
    if (!file) {
        return;
    }
    const extension = file.name.split(".").pop().toLowerCase();
    if (!allowedExtensions.includes(extension)) {
        statusText.textContent = "Unsupported file format.";
        return;
    }
    const transfer = new DataTransfer();
    transfer.items.add(file);
    fileInput.files = transfer.files;
    fileName.textContent = file.name;
    resultBox.classList.add("hidden");
    statusText.textContent = "";
});

function formatScore(data) {
    const value = data.score_type === "calibrated_probability"
        ? data.calibrated_probability
        : data.model_score;
    if (value === null || value === undefined || Number.isNaN(Number(value))) {
        return null;
    }
    return Number(value);
}

detectBtn.addEventListener("click", async () => {
    const file = fileInput.files[0];
    if (!file) {
        statusText.textContent = "Please select an image or video.";
        return;
    }
    const extension = file.name.split(".").pop().toLowerCase();
    if (!allowedExtensions.includes(extension)) {
        statusText.textContent = "Unsupported file format.";
        return;
    }
    if (file.size > 100 * 1024 * 1024) {
        statusText.textContent = "File size must be below 100 MB.";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("explain", explainInput.checked ? "1" : "0");

    detectBtn.disabled = true;
    statusText.textContent = "Analyzing media...";
    resultBox.classList.add("hidden");

    try {
        const response = await fetch("/detect", { method: "POST", body: formData });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Detection failed.");
        }

        const label = document.getElementById("resultLabel");
        const color = colors[data.result] || "#172033";
        label.textContent = data.result;
        label.style.color = color;
        document.getElementById("resultMessage").textContent = data.message || "";

        const numeric = formatScore(data);
        const scoreName = data.score_type === "calibrated_probability"
            ? "Calibrated probability"
            : "Uncalibrated model score";
        document.getElementById("scoreLine").firstChild.textContent = scoreName + ": ";
        document.getElementById("scoreValue").textContent = numeric === null
            ? "—"
            : numeric.toFixed(4);
        document.getElementById("scoreNote").textContent = data.score_type === "calibrated_probability"
            ? "This probability was adjusted on a validation split. It is still not a certainty."
            : "This number is the model output. It is not a verified confidence.";

        const progressBar = document.getElementById("progressBar");
        progressBar.style.width = numeric === null ? "0%" : `${Math.round(numeric * 1000) / 10}%`;
        progressBar.style.background = color;

        document.getElementById("mediaType").textContent = "Media type: " + (data.media_type || "—");
        document.getElementById("faceCount").textContent = "Usable faces: " + (data.faces_analyzed ?? "—");
        document.getElementById("frameCount").textContent = data.frames_analyzed
            ? "Frames scored: " + data.frames_analyzed
            : "";
        const stamps = data.suspicious_timestamps || [];
        document.getElementById("timestamps").textContent = stamps.length
            ? "Suspicious windows: " + stamps.map((item) => `${item.start_seconds.toFixed(2)}s–${item.end_seconds.toFixed(2)}s`).join(", ")
            : "";
        document.getElementById("duration").textContent = data.analysis_duration_ms
            ? "Analysis duration: " + Math.round(data.analysis_duration_ms) + " ms"
            : "";
        document.getElementById("modelVersion").textContent = data.model_version
            ? "Model version: " + data.model_version
            : "";

        const warnings = document.getElementById("warnings");
        warnings.innerHTML = "";
        (data.quality_warnings || []).forEach((warning) => {
            const item = document.createElement("li");
            item.textContent = warning;
            warnings.appendChild(item);
        });

        const heatmap = document.getElementById("heatmap");
        const heatmapNote = document.getElementById("heatmapNote");
        if (data.gradcam_png_base64) {
            heatmap.src = "data:image/png;base64," + data.gradcam_png_base64;
            heatmap.classList.remove("hidden");
            heatmapNote.textContent = data.gradcam_disclaimer || "";
        } else {
            heatmap.removeAttribute("src");
            heatmap.classList.add("hidden");
            heatmapNote.textContent = "";
        }

        resultBox.classList.remove("hidden");
        statusText.textContent = "Analysis completed.";
    } catch (error) {
        statusText.textContent = error.message;
    } finally {
        detectBtn.disabled = false;
    }
});
