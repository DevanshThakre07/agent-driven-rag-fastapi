let documentId = localStorage.getItem("rag_document_id") || "";

const pdfFile = document.getElementById("pdfFile");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const documentIdEl = document.getElementById("documentId");
const chatLog = document.getElementById("chatLog");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");

function setReadyState(ready) {
  questionInput.disabled = !ready;
  askBtn.disabled = !ready;
}

function showDocumentId() {
  if (documentId) {
    documentIdEl.textContent = `Document ID: ${documentId}`;
    setReadyState(true);
  }
}

function appendMessage(role, text, sources = []) {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const label = document.createElement("span");
  label.className = "label";
  label.textContent = role === "user" ? "You" : "Assistant";
  div.appendChild(label);

  const body = document.createElement("div");
  body.textContent = text;
  div.appendChild(body);

  if (sources.length > 0) {
    const src = document.createElement("div");
    src.className = "sources";
    src.textContent = `Sources: ${sources.join(", ")}`;
    div.appendChild(src);
  }

  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function uploadPdf() {
  const file = pdfFile.files[0];
  if (!file) {
    uploadStatus.textContent = "Please choose a PDF file first.";
    uploadStatus.className = "status error";
    return;
  }

  uploadBtn.disabled = true;
  uploadStatus.textContent = "Uploading and indexing...";
  uploadStatus.className = "status";

  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || data.error || "Upload failed");
    }

    documentId = data.document_id;
    localStorage.setItem("rag_document_id", documentId);
    uploadStatus.textContent = data.message;
    showDocumentId();
    chatLog.innerHTML = "";
    appendMessage("bot", "Document ready. Ask me anything about your PDF.");
  } catch (error) {
    uploadStatus.textContent = error.message;
    uploadStatus.className = "status error";
  } finally {
    uploadBtn.disabled = false;
  }
}

async function askQuestion() {
  const question = questionInput.value.trim();
  if (!question || !documentId) return;

  appendMessage("user", question);
  questionInput.value = "";
  askBtn.disabled = true;

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        document_id: documentId,
        question,
      }),
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || data.error || "Request failed");
    }

    appendMessage("bot", data.answer, data.sources || []);
  } catch (error) {
    appendMessage("bot", `Error: ${error.message}`);
  } finally {
    askBtn.disabled = false;
    questionInput.focus();
  }
}

uploadBtn.addEventListener("click", uploadPdf);
askBtn.addEventListener("click", askQuestion);
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") askQuestion();
});

showDocumentId();
if (documentId) {
  appendMessage("bot", "Using your last uploaded document. Upload a new PDF to replace it.");
}
