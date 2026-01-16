// ================================
// SOCKET.IO CONNECTION
// ================================
const socket = io({
    transports: ['polling'],
    upgrade: false,
    reconnection: true,
    reconnectionDelay: 1000,
    reconnectionDelayMax: 5000,
    reconnectionAttempts: 5,
    timeout: 60000
});

// ================================
// DOM ELEMENTS
// ================================
const webcam = document.getElementById("webcam");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("start-btn");
const analyzeBtn = document.getElementById("analyze-btn");
const downloadBtn = document.getElementById("download-btn");

const bufferText = document.getElementById("buffer-text");
const bufferProgress = document.getElementById("buffer-progress");

const riskPercentage = document.getElementById("risk-percentage");
const riskLevel = document.getElementById("risk-level");

const analysisCountEl = document.getElementById("analysis-count");
const avgRiskEl = document.getElementById("avg-risk");
const lastUpdateEl = document.getElementById("last-update");

const auList = document.getElementById("au-list");
const explanationText = document.getElementById("explanation-text");

const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = loadingOverlay.querySelector("p");

// ================================
// STATE
// ================================
let stream = null;
let mediaRecorder = null;
let recordedChunks = [];
let isRecording = false;
let analysisCount = 0;
let riskHistory = [];
let uploadInProgress = false;

// ================================
// CAMERA
// ================================
startBtn.addEventListener("click", async () => {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        webcam.srcObject = stream;
        analyzeBtn.disabled = false;
        startBtn.textContent = "📹 Camera Started";
        startBtn.disabled = true;
    } catch (error) {
        alert("Camera access denied: " + error.message);
    }
});

// ================================
// START RECORDING
// ================================
analyzeBtn.addEventListener("click", () => {
    if (isRecording) {
        stopRecordingAndAnalyze();
    } else {
        startRecording();
    }
});

function startRecording() {
    recordedChunks = [];
    
    const options = { mimeType: "video/webm;codecs=vp9" };
    
    if (!MediaRecorder.isTypeSupported(options.mimeType)) {
        options.mimeType = "video/webm;codecs=vp8";
    }
    if (!MediaRecorder.isTypeSupported(options.mimeType)) {
        options.mimeType = "video/webm";
    }

    mediaRecorder = new MediaRecorder(stream, options);

    mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
            recordedChunks.push(event.data);
        }
    };

    mediaRecorder.onstop = () => {
        console.log("Recording stopped");
    };

    mediaRecorder.start();
    isRecording = true;
    analyzeBtn.textContent = "⏹️ Stop & Analyze";
    bufferText.textContent = "🔴 Recording...";
    bufferProgress.style.width = "100%";
}

function stopRecordingAndAnalyze() {
    if (!mediaRecorder) return;

    mediaRecorder.stop();
    isRecording = false;
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "🔍 Analyze Now";

    loadingOverlay.style.display = "flex";
    loadingText.textContent = "Preparing video for upload...";

    setTimeout(() => {
        sendVideoToBackend();
    }, 1000);
}

// ================================
// SEND VIDEO TO BACKEND
// ================================
async function sendVideoToBackend() {
    if (uploadInProgress) {
        console.log("⚠️ Upload already in progress, ignoring");
        return;
    }
    
    uploadInProgress = true;
    
    try {
        loadingText.textContent = "Uploading video...";

        const blob = new Blob(recordedChunks, { type: "video/webm" });
        console.log(`📹 Video blob size: ${blob.size} bytes`);

        if (blob.size === 0) {
            throw new Error("Recorded video is empty. Please try recording again.");
        }

        const CHUNK_SIZE = 1024 * 1024;
        const totalChunks = Math.ceil(blob.size / CHUNK_SIZE);
        
        console.log(`📦 Splitting into ${totalChunks} chunks`);

        // Track which chunks were confirmed received
        const receivedChunks = new Set();
        
        // Listen for chunk confirmations
        const chunkConfirmHandler = (data) => {
            receivedChunks.add(data.chunk);
            console.log(`✅ Server confirmed chunk ${data.chunk}/${data.total_chunks - 1}`);
        };
        socket.on("chunk_received", chunkConfirmHandler);

        // Send all chunks without waiting for individual confirmations
        for (let i = 0; i < totalChunks; i++) {
            const start = i * CHUNK_SIZE;
            const end = Math.min(start + CHUNK_SIZE, blob.size);
            const chunk = blob.slice(start, end);
            const chunkData = await chunk.arrayBuffer();
            
            console.log(`📤 Sending chunk ${i}/${totalChunks - 1}, size: ${chunkData.byteLength} bytes`);
            
            // Send without blocking - fire and forget
            socket.emit("upload_chunk", {
                chunk: i,
                data: chunkData,
                total_chunks: totalChunks
            });

            const progress = Math.round(((i + 1) / totalChunks) * 100);
            bufferText.textContent = `Upload: ${progress}%`;
            bufferProgress.style.width = `${progress}%`;
            
            // Delay between chunks
            await new Promise(resolve => setTimeout(resolve, 150));
        }

        console.log("✅ All chunks sent! Waiting for confirmations...");
        loadingText.textContent = "Verifying upload...";

        // Wait up to 10 seconds for all confirmations
        const maxWaitTime = 10000;
        const startTime = Date.now();
        
        while (receivedChunks.size < totalChunks && (Date.now() - startTime) < maxWaitTime) {
            await new Promise(resolve => setTimeout(resolve, 200));
            bufferText.textContent = `Verified: ${receivedChunks.size}/${totalChunks} chunks`;
        }
        
        // Remove the handler
        socket.off("chunk_received", chunkConfirmHandler);

        if (receivedChunks.size === totalChunks) {
            console.log(`🎉 All ${totalChunks} chunks confirmed! Processing will start automatically...`);
            loadingText.textContent = "Processing video...";
            bufferText.textContent = "Processing...";
        } else {
            console.warn(`⚠️ Only ${receivedChunks.size}/${totalChunks} chunks confirmed, but continuing...`);
            loadingText.textContent = "Processing video...";
            bufferText.textContent = "Processing...";
        }

    } catch (error) {
        console.error("❌ Error sending video:", error);
        loadingOverlay.style.display = "none";
        alert("Error uploading video: " + error.message);
        analyzeBtn.disabled = false;
        bufferText.textContent = "Upload failed";
        bufferProgress.style.width = "0%";
    } finally {
        uploadInProgress = false;
    }
}

// ================================
// SOCKET EVENTS - CONNECTION
// ================================
socket.on("connect", () => {
    console.log("✅ Connected to server");
});

socket.on("disconnect", () => {
    console.log("⚠️ Disconnected from server");
});

socket.on("connect_error", (error) => {
    console.error("❌ Connection error:", error);
});

socket.on("response", data => {
    console.log("Server response:", data);
});

socket.on("all_chunks_received", data => {
    console.log(`🎉 Server confirmed all ${data.total_chunks} chunks! Processing started...`);
    loadingText.textContent = "All chunks uploaded. Processing...";
});

socket.on("processing_started", data => {
    loadingOverlay.style.display = "flex";
    loadingText.textContent = "Processing started...";
    console.log(data.status);
});

socket.on("processing_update", data => {
    loadingText.textContent = data.status;
    console.log(data.status);
});

// ================================
// ANALYSIS RESULT
// ================================
socket.on("analysis_complete", data => {
    console.log("Analysis complete:", data);

    if (data.status !== "success") {
        alert("Analysis failed: " + data.message);
        loadingOverlay.style.display = "none";
        analyzeBtn.disabled = false;
        return;
    }

    const probability = data.probability;
    const confidencePercent = Math.round(probability * 100);

    analysisCount++;
    riskHistory.push(confidencePercent);

    riskPercentage.textContent = `${confidencePercent}%`;
    riskLevel.textContent = getRiskLevel(confidencePercent);

    analysisCountEl.textContent = analysisCount;
    avgRiskEl.textContent =
        Math.round(riskHistory.reduce((a, b) => a + b, 0) / riskHistory.length) + "%";
    lastUpdateEl.textContent = new Date().toLocaleTimeString();

    auList.innerHTML = "";
    if (data.feature_stats && data.feature_stats.top_action_units) {
        const topAUs = data.feature_stats.top_action_units;
        if (topAUs.length > 0) {
            topAUs.forEach(au => {
                const chip = document.createElement("div");
                chip.className = "au-chip";
                chip.textContent = `${au.name} (${au.intensity.toFixed(2)})`;
                auList.appendChild(chip);
            });
        } else {
            auList.innerHTML = "<p class='placeholder-text'>No action units detected</p>";
        }
    } else {
        auList.innerHTML = "<p class='placeholder-text'>No AU data available</p>";
    }

    explanationText.textContent = data.explanation;
    updateChart(confidencePercent);

    loadingOverlay.style.display = "none";
    analyzeBtn.disabled = false;

    recordedChunks = [];
    bufferText.textContent = "Ready for next analysis";
    bufferProgress.style.width = "0%";
});

// ================================
// ERROR HANDLING
// ================================
socket.on("error", data => {
    console.error("Error from backend:", data);
    loadingOverlay.style.display = "none";
    analyzeBtn.disabled = false;
    
    let errorMsg = data.message || "Unknown error";
    if (data.error_type === "timeout") {
        errorMsg += "\n\nTry with a shorter video (under 30 seconds).";
    }
    alert("Error: " + errorMsg);
    
    bufferText.textContent = "Error occurred";
    bufferProgress.style.width = "0%";
});

// ================================
// UTILITY FUNCTIONS
// ================================
function getRiskLevel(percentage) {
    if (percentage >= 70) return "🔴 High Risk";
    if (percentage >= 50) return "🟡 Moderate Risk";
    if (percentage >= 30) return "🟠 Low Risk";
    return "🟢 Minimal Risk";
}

downloadBtn.addEventListener("click", () => {
    alert("Download feature coming soon");
});

// ================================
// CHART.JS
// ================================
const historyCtx = document.getElementById("history-chart").getContext("2d");

const historyChart = new Chart(historyCtx, {
    type: "line",
    data: {
        labels: [],
        datasets: [{
            label: "Confidence Score (%)",
            data: [],
            borderColor: "#6366f1",
            backgroundColor: "rgba(99, 102, 241, 0.1)",
            tension: 0.3,
            fill: true
        }]
    },
    options: {
        responsive: true,
        maintainAspectRatio: true,
        scales: {
            y: {
                min: 0,
                max: 100,
                title: {
                    display: true,
                    text: "Confidence (%)"
                }
            }
        },
        plugins: {
            legend: {
                display: true,
                labels: {
                    color: "#e5e7eb"
                }
            }
        }
    }
});

function updateChart(value) {
    historyChart.data.labels.push(`Analysis ${analysisCount}`);
    historyChart.data.datasets[0].data.push(value);
    historyChart.update();
}