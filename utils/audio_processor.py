import os
import re
import requests
import yt_dlp
from pydub import AudioSegment
from youtube_transcript_api import YouTubeTranscriptApi

# Folder to save downloaded audio files
DOWNLOAD_DIR = ".downloades"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# Get the YouTube video ID from the URL
def get_video_id(url):
    match = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([0-9A-Za-z_-]{11})", url)
    if match:
        return match.group(1)
    return url


# 1. Try getting captions directly from YouTube (free, works locally)
def fetch_youtube_transcript(url):
    video_id = get_video_id(url)
    transcript = YouTubeTranscriptApi.get_transcript(video_id)

    lines = []
    for item in transcript:
        seconds = int(item["start"])
        minutes = seconds // 60
        secs = seconds % 60
        lines.append(f"[{minutes:02d}:{secs:02d}] {item['text']}")

    return "\n".join(lines)


# 2. Fallback: Get transcript using Supadata API (works on Render)
def fetch_transcript_supadata(url):
    api_key = os.getenv("SUPADATA_API_KEY")
    if not api_key:
        raise Exception("SUPADATA_API_KEY is missing in environment variables.")

    response = requests.get(
        "https://api.supadata.ai/v1/transcript",
        params={"url": url, "text": "false"},
        headers={"x-api-key": api_key},
        timeout=130,
    )
    response.raise_for_status()
    data = response.json()

    content = data.get("content", "")
    if isinstance(content, list):
        lines = []
        for item in content:
            seconds = int(item.get("offset", 0) / 1000)
            minutes = seconds // 60
            secs = seconds % 60
            lines.append(f"[{minutes:02d}:{secs:02d}] {item.get('text', '')}")
        return "\n".join(lines)

    return str(content)


# 3. Fallback: Download audio from YouTube using yt-dlp
def download_youtube_audio(url):
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "nocheckcertificate": True,
        "quiet": True,
        "no_warnings": True,
    }

    if os.path.exists("cookies.txt"):
        ydl_opts["cookiefile"] = "cookies.txt"

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_name, _ = os.path.splitext(ydl.prepare_filename(info))
        return base_name + ".wav"


# Convert audio to 16kHz mono WAV (best format for Whisper)
def convert_to_wav(input_path):
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


# Split long audio into 2-minute chunks
def chunk_audio(wav_path, chunk_minutes=2):
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)

    return chunks


# Main function used by app.py
# Returns: ("transcript", text) OR ("chunks", list_of_wav_files)
def process_input_hybrid(source):
    # Case 1: YouTube URL
    if source.startswith("http://") or source.startswith("https://"):
        # Step 1: Try youtube-transcript-api
        print("Trying youtube-transcript-api...", flush=True)
        try:
            text = fetch_youtube_transcript(source)
            if text.strip():
                print("Got transcript from youtube-transcript-api.", flush=True)
                return "transcript", text
        except Exception as e:
            print(f"youtube-transcript-api failed: {e}", flush=True)

        # Step 2: Try Supadata API
        print("Trying Supadata API...", flush=True)
        try:
            text = fetch_transcript_supadata(source)
            if text.strip():
                print("Got transcript from Supadata API.", flush=True)
                return "transcript", text
        except Exception as e:
            print(f"Supadata API failed: {e}", flush=True)

        # Step 3: Try yt-dlp audio download
        print("Trying yt-dlp download...", flush=True)
        try:
            wav_path = download_youtube_audio(source)
            wav_path = convert_to_wav(wav_path)
            chunks = chunk_audio(wav_path)
            print(f"Created {len(chunks)} audio chunk(s).", flush=True)
            return "chunks", chunks
        except Exception:
            raise RuntimeError("YouTube blocked this link. Please upload an .mp3 or .wav file instead.")

    # Case 2: Local uploaded file
    print("Processing local file...", flush=True)
    wav_path = convert_to_wav(source)
    chunks = chunk_audio(wav_path)
    print(f"Created {len(chunks)} audio chunk(s).", flush=True)
    return "chunks", chunks


# Kept so old code calling process_input() still works
def process_input(source):
    kind, data = process_input_hybrid(source)
    if kind == "chunks":
        return data
    raise ValueError("Received transcript text instead of audio chunks. Use process_input_hybrid().")
