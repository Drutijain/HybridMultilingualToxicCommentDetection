const BACKEND_URLS = [
  "http://127.0.0.1:8000/api/predict",
  "http://localhost:8000/api/predict",
];

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type !== "detoxify_predict") {
    return false;
  }

  (async () => {
    for (const url of BACKEND_URLS) {
      try {
        const response = await fetch(url, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ text: message.text }),
        });

        const body = await response.json().catch(() => ({}));
        if (response.ok) {
          sendResponse({ ok: true, data: body });
          return;
        }

        sendResponse({ ok: false, error: body.detail || `Backend returned ${response.status}` });
        return;
      } catch (error) {
        console.error("Detoxify background fetch failed", url, error);
      }
    }

    sendResponse({ ok: false, error: "Unable to reach backend at localhost:8000." });
  })();

  return true;
});
