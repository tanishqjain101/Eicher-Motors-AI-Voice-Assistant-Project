const API_CANDIDATES = Array.from(new Set([
  "http://127.0.0.1:8010",
  "http://127.0.0.1:8000",
  "http://127.0.0.1:8011",
  localStorage.getItem("EICHER_API_BASE_URL"),
].filter(Boolean)));

const REQUEST_TIMEOUT_MS = 30000;
const RESTART_DELAY_MS = 800;

let apiBaseUrl = API_CANDIDATES[0];
let activeAssistant = false;
let isProcessing = false;
let isSpeaking = false;
let voiceReplyMuted = false;
let recognition = null;
let latestFinalTranscript = "";
let currentInterimTranscript = "";
let restartTimer = null;
let latestResolvedAudioUrl = "";

const SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition;

const startConversationButton = document.getElementById("startConversation");
const stopConversationButton = document.getElementById("stopConversation");
const muteVoiceReplyButton = document.getElementById("muteVoiceReply");
const clearTranscriptButton = document.getElementById("clearTranscript");
const testQuestionInput = document.getElementById("testQuestionInput");
const askAssistantButton = document.getElementById("askAssistant");
const micOrb = document.getElementById("micOrb");
const statusBadge = document.getElementById("statusBadge");
const backendStatus = document.getElementById("backendStatus");
const modelLoaded = document.getElementById("modelLoaded");
const ragReady = document.getElementById("ragReady");
const totalLatency = document.getElementById("totalLatency");
const conversationHint = document.getElementById("conversationHint");
const transcriptLog = document.getElementById("transcriptLog");
const latestDriverQuestion = document.getElementById("latestDriverQuestion");
const latestAssistantResponse = document.getElementById("latestAssistantResponse");
const manualSources = document.getElementById("manualSources");
const voiceAnswer = document.getElementById("voiceAnswer");
const audioReplyStatus = document.getElementById("audioReplyStatus");
const levelBar = document.getElementById("levelBar");
const eicherIntent = document.getElementById("eicherIntent");
const guardrailStatus = document.getElementById("guardrailStatus");
const modelUsed = document.getElementById("modelUsed");
const audioUrlDisplay = document.getElementById("audioUrlDisplay");
const playAssistantVoiceButton = document.getElementById("playAssistantVoice");
const sampleQuestions = document.querySelectorAll(".sample-question");
let latestAssistantResponsePayload = null;

function setStatus(text, mode = "idle") {
  statusBadge.textContent = text;
  statusBadge.dataset.mode = mode;
  conversationHint.textContent = text;
  micOrb.dataset.mode = mode;
}

function setControls(active) {
  startConversationButton.disabled = active;
  stopConversationButton.disabled = !active;
}

function statusText(value) {
  return value ? "Yes" : "No";
}

async function fetchWithTimeout(url, options = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timeoutId);
  }
}

async function loadHealth() {
  for (const candidate of API_CANDIDATES) {
    try {
      const response = await fetchWithTimeout(`${candidate}/health`);
      if (!response.ok) {
        throw new Error("Health check failed");
      }

      const data = await response.json();
      apiBaseUrl = candidate;
      backendStatus.textContent = data.status || "ok";
      modelLoaded.textContent = statusText(data.model_loaded);
      ragReady.textContent = statusText(data.rag_ready);
      return;
    } catch (error) {
      backendStatus.textContent = "Offline";
      modelLoaded.textContent = "Unknown";
      ragReady.textContent = "Unknown";
    }
  }
}

function addTranscriptEntry(role, text) {
  if (role === "driver") {
    latestDriverQuestion.textContent = text || "Speech not detected.";
  } else {
    latestAssistantResponse.textContent = text;
  }

  if (!transcriptLog) {
    return;
  }

  const entry = document.createElement("div");
  entry.className = `transcript-entry ${role}`;

  const label = document.createElement("span");
  label.textContent =
    role === "driver" ? "Driver Question" : "Assistant Response";

  const body = document.createElement("p");
  body.textContent = text;

  entry.append(label, body);
  transcriptLog.appendChild(entry);
  transcriptLog.scrollTop = transcriptLog.scrollHeight;
}

function addThinkingBubble() {
  latestAssistantResponse.textContent = "Processing...";
  const bubble = document.createElement("div");
  bubble.className = "transcript-entry assistant thinking";
  bubble.id = "thinkingBubble";
  bubble.innerHTML = "<span>Assistant Response</span><p>Processing...</p>";
  transcriptLog?.appendChild(bubble);
  if (transcriptLog) {
    transcriptLog.scrollTop = transcriptLog.scrollHeight;
  }
}

function removeThinkingBubble() {
  document.getElementById("thinkingBubble")?.remove();
}

function previewText(text, maxLength = 220) {
  if (!text) {
    return "No preview available.";
  }

  const compact = String(text).replace(/\s+/g, " ").trim();
  return compact.length > maxLength
    ? `${compact.slice(0, maxLength).trim()}...`
    : compact;
}

function renderSources(sources) {
  if (!manualSources) {
    return;
  }

  manualSources.innerHTML = "";

  if (!Array.isArray(sources) || sources.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No sources retrieved yet.";
    manualSources.appendChild(empty);
    return;
  }

  sources.forEach((source) => {
    const card = document.createElement("article");
    card.className = "source-card";

    const filename = document.createElement("strong");
    filename.textContent =
      source.filename || source.source || "cached_common_question";

    const page = document.createElement("span");
    page.textContent = `Page: ${source.page_number || "N/A"}`;

    const preview = document.createElement("p");
    preview.textContent = previewText(source.text || source.matched_question);

    card.append(filename, page, preview);
    manualSources.appendChild(card);
  });
}

function renderAssistantDetails(data) {
  if (eicherIntent) {
    eicherIntent.textContent = data.intent || "UNCLEAR";
  }
  if (guardrailStatus) {
    guardrailStatus.textContent = data.category || "UNCLEAR";
  }
  if (modelUsed) {
    modelUsed.textContent = data.model_used || "-";
  }
  if (audioUrlDisplay) {
    audioUrlDisplay.textContent = data.answer_audio_url || "-";
  }
}

function resolveAudioUrl(audioUrl) {
  if (!audioUrl) {
    return null;
  }
  return new URL(audioUrl, `${apiBaseUrl}/`).href;
}

function createRecognition() {
  if (!SpeechRecognition) {
    return null;
  }

  const nextRecognition = new SpeechRecognition();
  nextRecognition.lang = "hi-IN";
  nextRecognition.interimResults = true;
  nextRecognition.continuous = false;

  nextRecognition.onstart = () => {
    latestFinalTranscript = "";
    currentInterimTranscript = "";
    latestDriverQuestion.textContent = "Listening...";
    levelBar.style.width = "70%";
    setStatus("Listening...", "listening");
  };

  nextRecognition.onresult = (event) => {
    let interimTranscript = "";

    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      const transcript = event.results[index][0].transcript.trim();
      if (event.results[index].isFinal) {
        latestFinalTranscript = `${latestFinalTranscript} ${transcript}`.trim();
      } else {
        interimTranscript = `${interimTranscript} ${transcript}`.trim();
      }
    }

    currentInterimTranscript = interimTranscript;
    latestDriverQuestion.textContent =
      latestFinalTranscript || currentInterimTranscript || "Listening...";
  };

  nextRecognition.onerror = (event) => {
    console.error("Speech recognition error", event.error);
    if (event.error === "not-allowed" || event.error === "service-not-allowed") {
      activeAssistant = false;
      setControls(false);
      setStatus("Microphone blocked", "error");
      addTranscriptEntry("assistant", "Microphone permission allow karein, phir Start Voice Assistant dabayein.");
    }
  };

  nextRecognition.onend = () => {
    levelBar.style.width = "0%";
    if (!activeAssistant || isProcessing || isSpeaking) {
      return;
    }

    const finalText = latestFinalTranscript.trim();
    if (finalText) {
      sendTextQuery(finalText, { fromVoice: true });
      return;
    }

    latestDriverQuestion.textContent = "Speech not detected. Please try again.";
    setStatus("Ready", "idle");
    restartListeningSoon();
  };

  return nextRecognition;
}

function startListening() {
  if (!activeAssistant || isProcessing || isSpeaking) {
    return;
  }

  if (!SpeechRecognition) {
    setStatus("Speech API not supported", "error");
    addTranscriptEntry("assistant", "Is browser mein Web Speech API support nahi hai. Chrome/Edge use karein.");
    stopConversation();
    return;
  }

  clearTimeout(restartTimer);
  recognition?.abort();
  recognition = createRecognition();

  try {
    recognition.start();
  } catch (error) {
    console.error("Recognition start failed", error);
    restartListeningSoon();
  }
}

function restartListeningSoon() {
  clearTimeout(restartTimer);
  if (!activeAssistant) {
    return;
  }
  restartTimer = setTimeout(startListening, RESTART_DELAY_MS);
}

async function sendTextQuery(queryOverride = "", options = {}) {
  const querySource =
    typeof queryOverride === "string" ? queryOverride : testQuestionInput.value;
  const query = querySource.trim();
  if (!query || isProcessing || isSpeaking) {
    return;
  }

  testQuestionInput.value = query;
  isProcessing = true;
  askAssistantButton.disabled = true;
  setStatus("Processing...", "processing");

  if (options.fromVoice) {
    addTranscriptEntry("driver", query);
  }
  addThinkingBubble();

  try {
    const response = await fetchWithTimeout(`${apiBaseUrl}/text-query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });

    if (!response.ok) {
      throw new Error(`Backend returned ${response.status}`);
    }

    const data = await response.json();
    removeThinkingBubble();
    renderResponse(data, { skipDriverBubble: options.fromVoice });
    loadHealth();
  } catch (error) {
    console.error("Text query failed", error);
    removeThinkingBubble();
    addTranscriptEntry("assistant", `Request failed on ${apiBaseUrl}: ${error.message}`);
    setStatus("Request failed", "error");
    isProcessing = false;
    if (activeAssistant) {
      restartListeningSoon();
    }
  } finally {
    askAssistantButton.disabled = false;
  }
}

function renderResponse(data, options = {}) {
  console.log("Full backend response:", data);
  console.log("Answer text:", data.answer_text);
  console.log("Audio URL:", data.answer_audio_url);
  latestAssistantResponsePayload = data;

  const userText = data.detected_query_text || "Speech not detected.";
  const assistantText = data.answer_text || "No answer returned.";

  if (!options.skipDriverBubble) {
    addTranscriptEntry("driver", userText);
  }
  addTranscriptEntry("assistant", assistantText);
  renderSources(data.retrieved_sources);
  renderAssistantDetails(data);

  totalLatency.textContent = data.latency?.total_ms
    ? `${data.latency.total_ms} ms${data.demo_mode ? " demo mode" : ""}`
    : "Latency not returned.";

  speakAssistantResponse(data);
}

function speakAssistantResponse(response) {
  latestAssistantResponsePayload = response;
  const audioUrl = resolveAudioUrl(response.answer_audio_url);
  latestResolvedAudioUrl = audioUrl || "";

  if (audioUrl && !voiceReplyMuted) {
    console.log("Playing backend audio");
    playBackendAudio(audioUrl, response.answer_text);
    return;
  }

  console.log("Backend audio failed, using browser speech");
  speakWithBrowser(response.answer_text);
}

function playBackendAudio(audioUrl, fallbackText) {
  isProcessing = false;

  voiceAnswer.src = audioUrl;
  voiceAnswer.hidden = false;
  playAssistantVoiceButton.hidden = true;
  isSpeaking = true;
  audioReplyStatus.textContent = "Speaking...";
  setStatus("Speaking...", "speaking");

  voiceAnswer.onended = finishAssistantSpeech;
  voiceAnswer.onerror = () => {
    console.log("Backend audio failed, using browser speech");
    showPlayAssistantVoiceButton();
    speakWithBrowser(fallbackText, { showManualButton: true });
  };

  voiceAnswer.play().catch(() => {
    console.log("Backend audio failed, using browser speech");
    showPlayAssistantVoiceButton();
    speakWithBrowser(fallbackText, { showManualButton: true });
  });
}

function finishAssistantSpeech() {
    isSpeaking = false;
    console.log("Speech finished");
    audioReplyStatus.textContent = "Ready for next question";
    setStatus("Ready for next question", "idle");
    restartListeningSoon();
}

function showPlayAssistantVoiceButton() {
  playAssistantVoiceButton.hidden = false;
}

function speakWithBrowser(text, options = {}) {
  isProcessing = false;
  if (!text) {
    audioReplyStatus.textContent = "No answer text to read.";
    setStatus("Ready for next question", "idle");
    restartListeningSoon();
    return;
  }

  if (!window.speechSynthesis) {
    audioReplyStatus.textContent = "Voice unavailable. Read the response on screen.";
    showPlayAssistantVoiceButton();
    setStatus("Ready for next question", "idle");
    restartListeningSoon();
    return;
  }

  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "hi-IN";
  utterance.rate = 0.95;
  utterance.pitch = 1;

  isSpeaking = true;
  playAssistantVoiceButton.hidden = options.showManualButton ? false : true;
  audioReplyStatus.textContent = "Speaking with browser voice...";
  setStatus("Speaking...", "speaking");

  utterance.onend = finishAssistantSpeech;
  utterance.onerror = () => {
    isSpeaking = false;
    audioReplyStatus.textContent = "Speech failed. Use Play Assistant Voice.";
    showPlayAssistantVoiceButton();
    setStatus("Ready for next question", "idle");
    restartListeningSoon();
  };

  window.speechSynthesis.speak(utterance);
}

function startConversation() {
  activeAssistant = true;
  setControls(true);
  setStatus("Ready", "idle");
  startListening();
}

function stopConversation() {
  activeAssistant = false;
  isProcessing = false;
  isSpeaking = false;
  clearTimeout(restartTimer);
  recognition?.abort();
  setControls(false);
  voiceAnswer.pause();
  levelBar.style.width = "0%";
  setStatus("Idle", "idle");
}

function clearTranscript() {
  if (transcriptLog) {
    transcriptLog.innerHTML = "";
  }
  if (latestDriverQuestion) {
    latestDriverQuestion.textContent = "No question yet.";
  }
  const greeting =
    "Namaste. Main Eicher vehicle, service aur manual related sawaalon mein madad kar sakta hoon.";
  if (latestAssistantResponse) {
    latestAssistantResponse.textContent = greeting;
  }
  addTranscriptEntry("assistant", greeting);
  renderSources([]);
  renderAssistantDetails({});
  if (totalLatency) {
    totalLatency.textContent = "No request yet";
  }
  if (audioReplyStatus) {
    audioReplyStatus.textContent = "No audio reply yet.";
  }
  if (voiceAnswer) {
    voiceAnswer.removeAttribute("src");
    voiceAnswer.hidden = true;
  }
  latestAssistantResponsePayload = null;
  latestResolvedAudioUrl = "";
  if (playAssistantVoiceButton) {
    playAssistantVoiceButton.hidden = true;
  }
  window.speechSynthesis?.cancel();
}

startConversationButton.addEventListener("click", startConversation);
stopConversationButton.addEventListener("click", stopConversation);
micOrb.addEventListener("click", () => {
  if (activeAssistant) {
    stopConversation();
  } else {
    startConversation();
  }
});
clearTranscriptButton.addEventListener("click", clearTranscript);
askAssistantButton.addEventListener("click", () => sendTextQuery());
testQuestionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    sendTextQuery();
  }
});
muteVoiceReplyButton.addEventListener("click", () => {
  voiceReplyMuted = !voiceReplyMuted;
  muteVoiceReplyButton.textContent = voiceReplyMuted
    ? "Unmute Voice Reply"
    : "Mute Voice Reply";
  if (voiceReplyMuted) {
    voiceAnswer.pause();
    window.speechSynthesis?.cancel();
  }
});

playAssistantVoiceButton.addEventListener("click", () => {
  if (!latestAssistantResponsePayload) {
    return;
  }

  if (latestResolvedAudioUrl && !voiceReplyMuted) {
    console.log("Playing backend audio");
    playBackendAudio(latestResolvedAudioUrl, latestAssistantResponsePayload.answer_text);
    return;
  }

  speakWithBrowser(latestAssistantResponsePayload.answer_text, {
    showManualButton: true,
  });
});

sampleQuestions.forEach((button) => {
  button.addEventListener("click", () => {
    sendTextQuery(button.dataset.query || button.textContent.trim());
  });
});

setControls(false);
setStatus("Idle", "idle");
loadHealth();
