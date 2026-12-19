# Prompt for GitHub Copilot (attach your Dribbble screenshot to the chat)

I have a working voice-assistant web app. Restyle the frontend to match the attached design screenshot.

Rules:
- Only change `frontend/index.html` and `frontend/style.css`. You may add fonts or images inside `frontend/`.
  Do NOT change `frontend/app.js`, `src/api.py` or anything else.
- Keep these element ids exactly: `conversation`, `text-form`, `text-input`, `send-btn`, `mic-btn`,
  `status`, `speak-toggle`. Keep a `<span class="mic-label">` inside `#mic-btn`, and keep the
  `<script src="app.js"></script>` tag.
- `app.js` creates messages with these classes, so style them: `.msg.user`, `.msg.bot`, `.msg.error`,
  and inside a bot message `.msg-text`, `.meta`, `.unsure`.
- While recording, `#mic-btn` has `aria-pressed="true"`. Style that state (for example a pulsing red button).
- It must work from 360 px wide up, with no horizontal scrolling.
- Use the design as inspiration for layout, colours and typography. Do not copy its logos or text.

To check: run `python src/api.py` and open http://127.0.0.1:8000
