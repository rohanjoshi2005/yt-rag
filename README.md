<img width="1920" height="898" alt="image" src="https://github.com/user-attachments/assets/88ca41b2-4a53-4b43-b416-2d8596128949" />

# yt-rag

Ask a question about the lecture playlist and get an answer, with a link to
the exact moment in the video it comes from.

The playlist is already transcribed, chunked, and embedded — the search
index (`qdrant/`) is committed to this repo. You don't need to run any of
the ingestion pipeline yourself. You just need your own free Gemini API key
to generate answers.

## Setup

1. **Clone this repo**
   ```
   git clone <repo-url>
   cd yt-rag
   ```

2. **Create a virtual environment and install dependencies**
   ```
   python -m venv venv
   ```
   Windows:
   ```
   .\venv\Scripts\Activate.ps1
   ```
   macOS/Linux:
   ```
   source venv/bin/activate
   ```
   Then:
   ```
   pip install -r requirements.txt
   ```

3. **Get your own free Gemini API key**
   - Go to [aistudio.google.com](https://aistudio.google.com)
   - Sign in, click "Get API key", create one
   - This is free — no credit card needed

4. **Create a `.env` file** in the project root (same folder as this README):
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Do NOT commit this file or share your key — it's yours alone, tied to
   your own free-tier usage.

5. **Run the search server**
   ```
   uvicorn api.main:app --reload
   ```

6. **Open your browser** to `http://127.0.0.1:8000` and start asking questions.

## Something not working?

- **First search is slow (~10-15s)** — this is expected, it's loading the
  embedding model into memory. Every search after that is fast.
- **"GEMINI_API_KEY not set" error** — check step 4; the `.env` file must be
  in the project root, not inside `ytrag/` or `api/`.
- **Import errors on startup** — make sure your virtual environment is
  activated (you should see `(venv)` at the start of your terminal prompt)
  before running `pip install` or `uvicorn`.




