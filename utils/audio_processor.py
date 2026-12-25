import os
import re
import yt_dlp
from pydub import AudioSegment
from youtube_transcript_api import YouTubeTranscriptApi

# Download Directory 
DOWNLOAD_DIR = '.downloades'
os.makedirs(DOWNLOAD_DIR,exist_ok = True)

# Extract Video Id
def get_video_id(url: str) -> str:
    """Extracts the 11-character YouTube video ID from common URL formats."""
    match = re.search(r"(?:v=|youtu\.be/|embed/|shorts/)([0-9A-Za-z_-]{11})", url)
    return match.group(1) if match else url

# Fetching Already Video's existing captions/transcript directly with timestamps
def fetch_youtube_transcript(url: str) -> str:
    """Fetches YouTube captions directly with [MM:SS] timestamps (no audio download)."""
    video_id = get_video_id(url)
    transcript = YouTubeTranscriptApi.get_transcript(video_id)
    lines = []
    for item in transcript:
        start = int(item["start"])
        mm, ss = divmod(start, 60)
        lines.append(f"[{mm:02d}:{ss:02d}] {item['text']}")
    return "\n".join(lines)

# Download Audio from yt Video (Fallback when captions are unavailable)
def download_youtube_audio(url :str) ->str:
    """Downloads the best quality audio from a YouTube URL and converts it to WAV."""
    
    # Define the output template (filename and extension placeholder) 
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        'cookiefile': 'cookies.txt',
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",  # wav Format Downloading 
                "preferredquality": "192",
            }
        ],
        "nocheckcertificate": True,
        "quiet": True, # Suppresses massive terminal logs
        'no_warnings': True,
    }
    
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        # Extracts metadata and downloads the file
        info = ydl.extract_info(url, download=True)
        base, _ = os.path.splitext(ydl.prepare_filename(info))
        filename = base + ".wav"
    return filename



# Converting into wav Enforcement , if download any wrong format
''' Speech-to-text APIs (like Whisper) perform best when audio is in a specific format (16kHz, single-channel WAV) and will crash if files are too large. '''

def convert_to_wav(input_path: str) -> str:
    """Converts local files to a strict 16kHz Mono WAV format for optimized AI transcription."""
    # Creates a new filename for the converted file
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path) #  Load the full audio file
    
    # STANDARDIZATION STEP:
    # set_channels(1) = Mono audio (left/right channels merged). 
    # set_frame_rate(16000) = 16kHz sample rate. This is exactly what Whisper is trained on.
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz , setting channel 1 : mono channel
    audio.export(output_path, format="wav")
    return output_path


# chunking the Whole Audio into 10 min per parts
def chunk_audio(wav_path : str , chunk_minutes : int = 2) -> list:
    audio = AudioSegment.from_wav(wav_path) # load full Audio file (in Milliseconds time format)
    chunk_ms = chunk_minutes * 60 * 1000  # # Define chunk length in milliseconds (3 minutes = 600,000 ms)

    chunks = []

    for i, start in enumerate(range(0,len(audio),chunk_ms)):
        chunk = audio[start : start + chunk_ms]  # Slicing / cutting whole audio into 10 mins per part
        chunk_path = f"{wav_path}_chunk_{i}.wav"     # Save file as Chunk 1 , chunk 2 (i : indicate index / chunk no)
        chunk.export(chunk_path , format = "wav")   # # Export the chunk
        chunks.append(chunk_path)     
    
    return chunks

# Hybrid router: returns ("transcript", str) or ("chunks", list)
def process_input_hybrid(source: str) -> tuple[str, object]:
    """
    Routes YouTube URLs through youtube-transcript-api first, falling back to
    yt-dlp + Whisper chunking if captions are unavailable or blocked.
    Local files go straight through WAV conversion and chunking.
    """
    # Route 1: It's a web link
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Trying youtube-transcript-api first...",flush=True)
        try:
            transcript_text = fetch_youtube_transcript(source)
            if transcript_text.strip():
                print("Transcript fetched via youtube-transcript-api.", flush=True)
                return "transcript", transcript_text
        except Exception as api_err:
            print(f"Transcript API unavailable ({api_err}). Falling back to yt-dlp...", flush=True)

        try:
            print("Downloading audio via yt-dlp...", flush=True)
            wav_path = download_youtube_audio(source)
            wav_path = convert_to_wav(wav_path)
            print("Chunking audio...")
            chunks = chunk_audio(wav_path)
            print(f"Audio ready — {len(chunks)} chunk(s) created.", flush=True)
            return "chunks", chunks
            
        except Exception:
            raise RuntimeError("YouTube blocked this link. Please upload an .mp3 or .wav file instead.")

    
        
    # Route 2: It's a local file upload (e.g., from Streamlit)
    print("Detected local file. Converting to WAV...")
    wav_path = convert_to_wav(source)
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return "chunks", chunks


def process_input(source: str) -> list:
    """Kept for backward compatibility if any caller still expects audio chunks."""
    kind, data = process_input_hybrid(source)
    if kind == "chunks":
        return data
    raise ValueError("Got a text transcript instead of audio chunks; use process_input_hybrid().")

