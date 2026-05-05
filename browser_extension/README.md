# Detoxify Browser Extension

This extension lets you select text on any webpage and analyze it with the Detoxify model.

## What it does
- Detects text selected in the browser
- Sends the selected comment to the local backend
- Opens a modal overlay with:
  - toxicity severity
  - classification scores
  - highlighted toxic trigger words

## Install the extension
1. Open Chrome/Edge and go to `chrome://extensions/`.
2. Enable `Developer mode`.
3. Click `Load unpacked`.
4. Select the `browser_extension` folder from this repo.

## Use it
1. Start the backend service (see `../backend/README.md`).
2. Open a page like YouTube, Twitter, or any social media site.
3. Select a comment or text.
4. Click `Analyze comment`.
5. The modal will appear with severity and highlight results.

## Troubleshooting
- If the button appears but nothing happens, open DevTools (`F12`) on the webpage and check the Console for `Detoxify:` logs.
- Make sure to inspect the page console, not the extension service worker console.
- Verify the backend is running with:

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d "{\"text\": \"test\"}"
```

- If the backend is not running, start it with:

```bash
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```
