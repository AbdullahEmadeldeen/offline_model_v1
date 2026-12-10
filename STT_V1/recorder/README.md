# Anonymous Egyptian Arabic Voice Recorder

A minimal, anonymous Streamlit web app for collecting real Egyptian Arabic voice recordings (16 kHz, mono, 16-bit PCM `.wav`) directly into a Google Drive folder alongside a `recordings.csv` metadata manifest.

## Features

- **Completely anonymous:** No sign-in, no names, no speaker IDs, no personal metadata collected.
- **3–4 second auto-stop recorder:** One click starts a timed recording (3.0s / 3.5s / 4.0s) with a live timer and level meter, encoding directly to 16 kHz mono 16-bit PCM `.wav` (plus a manual `st.audio_input` fallback toggle).
- **Balanced random sentence viewer:** Prioritizes under-recorded sentences randomly and avoids repeating sentences within a session (with a Pure Random option and Skip button).
- **Google Drive folder + CSV sync:** Saves `{YYYYMMDD_HHMMSS}_{unique_id}.wav` in your configured Drive folder and updates `recordings.csv` with `recording_id`, `date_utc`, `audio_filename`, `drive_file_id`, `prompt_id`, `sentence`, `category`, `duration_sec`, and `sample_rate_hz`.
- **Local fallback:** If `.streamlit/secrets.toml` is not configured, saves locally under `recorder/local_recordings/` for easy testing.

## Quick Local Run

```powershell
cd recorder
pip install -r requirements.txt
streamlit run app.py
```

## Connecting Your Google Drive Folder

> [!NOTE]
> Personal `@gmail.com` Google Drive accounts do not give storage quota to standalone Google Cloud **Service Accounts** unless you upload to a Google Workspace **Shared Drive**. For personal Google Drive, use **OAuth2 Refresh Token** mode (`setup_drive_auth.py`).

1. In [Google Cloud Console](https://console.cloud.google.com/):
   - Enable the **Google Drive API**.
   - Under **APIs & Services → Credentials**, create an **OAuth client ID** of type **Desktop app** and download `client_secret.json`.
2. Run the one-time setup helper from `recorder/`:

```powershell
python setup_drive_auth.py --client-secrets path\to\client_secret.json --folder-name Egyptian_STT_Recordings
```

This opens Google sign-in once for **your** account, creates `Egyptian_STT_Recordings` in your Google Drive, and writes `recorder/.streamlit/secrets.toml` (ignored by git).

3. To deploy publicly on **Streamlit Community Cloud** (so contributors record anonymously with zero login):
   - Point Streamlit Cloud to `recorder/app.py`.
   - Copy the contents of `recorder/.streamlit/secrets.toml` into **App Settings → Secrets**.
