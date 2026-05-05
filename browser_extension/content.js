let currentHighlightButton = null;
let currentSelectionText = "";
let currentModal = null;

console.log("Detoxify extension content script loaded");
createStatusBadge("Detoxify ready");

function createStatusBadge(text) {
  let badge = document.getElementById("detoxify-status-badge");
  if (!badge) {
    badge = document.createElement("div");
    badge.id = "detoxify-status-badge";
    badge.style.position = "fixed";
    badge.style.right = "16px";
    badge.style.bottom = "16px";
    badge.style.zIndex = 2147483647;
    badge.style.padding = "8px 12px";
    badge.style.background = "rgba(15, 23, 42, 0.92)";
    badge.style.color = "#fff";
    badge.style.fontSize = "12px";
    badge.style.borderRadius = "999px";
    badge.style.fontFamily = "Arial, sans-serif";
    badge.style.boxShadow = "0 16px 40px rgba(15, 23, 42, 0.3)";
    badge.style.pointerEvents = "none";
    document.body.appendChild(badge);
  }
  badge.textContent = text;
}

function removeHighlightButton() {
  if (currentHighlightButton) {
    currentHighlightButton.remove();
    currentHighlightButton = null;
  }
}

function removeModal() {
  if (currentModal) {
    currentModal.remove();
    currentModal = null;
  }
}

function escapeHtml(str) {
  return str.replace(/[&<>"]+/g, (match) => {
    const escapeMap = {
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
    };
    return escapeMap[match];
  });
}

function createHighlightButton(x, y, text) {
  removeHighlightButton();
  currentSelectionText = text;
  console.log("Detoxify: selection detected", text);

  const button = document.createElement("button");
  button.type = "button";
  button.id = "detoxify-select-button";
  button.textContent = "Analyze comment";
  button.style.position = "fixed";
  button.style.left = `${x}px`;
  button.style.top = `${y}px`;
  button.style.zIndex = 2147483647;
  button.style.background = "#1f2937";
  button.style.color = "#ffffff";
  button.style.border = "none";
  button.style.padding = "8px 12px";
  button.style.borderRadius = "999px";
  button.style.boxShadow = "0 8px 24px rgba(15, 23, 42, 0.3)";
  button.style.cursor = "pointer";
  button.style.fontSize = "13px";
  button.style.fontFamily = "Arial, sans-serif";
  button.addEventListener("click", async (event) => {
    event.preventDefault();
    event.stopPropagation();
    console.log("Detoxify: analyze button clicked", currentSelectionText);
    await analyzeSelection();
  });
  button.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    event.stopPropagation();
    console.log("Detoxify: analyze button pointerdown", currentSelectionText);
  });

  document.body.appendChild(button);
  currentHighlightButton = button;
}

async function analyzeSelection() {
  if (!currentSelectionText) {
    console.warn("Detoxify: no selection text available.");
    return;
  }

  removeModal();
  createStatusBadge("Analyzing...");

  try {
    console.log("Detoxify: sending text to background script", currentSelectionText);
    const response = await new Promise((resolve) => {
      chrome.runtime.sendMessage(
        { type: "detoxify_predict", text: currentSelectionText },
        resolve
      );
    });

    if (!response) {
      console.error("Detoxify: no response from background script");
      createStatusBadge("Background error");
      showModal({
        title: "Detoxify analysis failed",
        description: "No response from the extension background script.",
        severity: "Error",
        selected_html: escapeHtml(currentSelectionText),
      });
      return;
    }

    if (!response.ok) {
      console.error("Detoxify: background returned error", response.error);
      createStatusBadge("Backend error");
      showModal({
        title: "Detoxify analysis failed",
        description: response.error || "Unable to reach backend.",
        severity: "Error",
        selected_html: escapeHtml(currentSelectionText),
      });
      return;
    }

    const data = response.data;
    console.log("Detoxify: background response", data);
    createStatusBadge("Analysis complete");
    showModal(data);
  } catch (error) {
    console.error("Detoxify: backend request failed", error);
    createStatusBadge("Backend unavailable");
    showModal({
      title: "Backend unavailable",
      description: "Please start the local Detoxify backend at http://127.0.0.1:8000 or http://localhost:8000.",
      severity: "Offline",
      selected_html: escapeHtml(currentSelectionText),
    });
  }
}

function showModal(data) {
  removeModal();

  const overlay = document.createElement("div");
  overlay.id = "detoxify-modal-overlay";
  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) {
      removeModal();
    }
  });

  const modal = document.createElement("div");
  modal.id = "detoxify-modal";
  modal.style.position = "relative";
  modal.style.zIndex = 2147483647;
  console.log("Detoxify: showing modal", data);
  modal.innerHTML = `
    <div class="detoxify-modal-card">
      <button class="detoxify-modal-close" aria-label="Close">×</button>
      <div class="detoxify-modal-header">
        <div>
          <h2>Detoxify analysis</h2>
          <p class="detoxify-modal-subtitle">Severity: <strong>${escapeHtml(data.severity || "Unknown")}</strong></p>
        </div>
      </div>
      <div class="detoxify-modal-block">
        <span class="detoxify-badge">Selected comment</span>
        <div class="detoxify-selected-text">${data.selected_html || escapeHtml(data.text || "")}</div>
      </div>
      <div class="detoxify-modal-block">
        <span class="detoxify-badge">Detailed scores</span>
        <div class="detoxify-score-grid">
          ${Object.entries(data.scores || {}).map(
            ([label, score]) => `
              <div class="detoxify-score-item">
                <span class="detoxify-score-label">${escapeHtml(label)}</span>
                <span class="detoxify-score-value">${(score * 100).toFixed(1)}%</span>
              </div>
            `
          ).join("")}
        </div>
      </div>
      <div class="detoxify-modal-block">
        <span class="detoxify-badge">Highlights</span>
        <div class="detoxify-highlight-list">
          ${((data.highlight || []).length > 0)
            ? data.highlight.map((word) => `<span>${escapeHtml(word)}</span>`).join("")
            : `<span class="detoxify-empty">No explicit matches found. Review the full comment above.</span>`}
        </div>
      </div>
    </div>
  `;

  modal.querySelector(".detoxify-modal-close").addEventListener("click", removeModal);
  overlay.appendChild(modal);
  document.body.appendChild(overlay);
  currentModal = overlay;
}

function handleSelection(event) {
  const selection = window.getSelection();
  const text = selection ? selection.toString().trim() : "";
  if (!text || text.length < 5) {
    removeHighlightButton();
    return;
  }

  const range = selection.getRangeAt(0);
  const rect = range.getBoundingClientRect();
  if (!rect || (rect.width === 0 && rect.height === 0)) {
    removeHighlightButton();
    return;
  }

  createHighlightButton(rect.right + 8, rect.top - 24, text);
}

document.addEventListener("mouseup", handleSelection);
document.addEventListener("keyup", (event) => {
  if (event.key === "Escape") {
    removeModal();
    removeHighlightButton();
  }
});

document.addEventListener("scroll", () => {
  removeHighlightButton();
}, true);
