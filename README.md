# AI Audio Transcriber

A Python script that transcribes audio files and generates summaries using OpenAI's Whisper and GPT models.

## Features

- Supports multiple audio formats (mp4, m4a, wav, mp3, etc.)
- Transcribes audio using OpenAI Whisper API
- Generates summaries using OpenAI GPT models
- Outputs both transcription and summary as text files

## Requirements

- Python 3.8 or higher
- OpenAI API key
- FFmpeg (required for audio processing - see installation notes below)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd AI-audio-transcriber-script
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install FFmpeg (required for audio processing):
   - **Windows**: Download from [FFmpeg website](https://ffmpeg.org/download.html) or use chocolatey:
     ```bash
     choco install ffmpeg
     ```
   - **macOS**: 
     ```bash
     brew install ffmpeg
     ```
   - **Linux**:
     ```bash
     sudo apt-get install ffmpeg  # Ubuntu/Debian
     sudo yum install ffmpeg      # CentOS/RHEL
     ```

4. Set up your OpenAI API key:
   - Option 1: Create a `.env` file in the project root (recommended)
   ```bash
   # Create .env file
   echo "OPENAI_API_KEY=your-api-key-here" > .env
   ```
   
   Or manually create a `.env` file with:
   ```
   OPENAI_API_KEY=your-api-key-here
   ```
   
   - Option 2: Set as environment variable
   ```bash
   # Windows (PowerShell)
   $env:OPENAI_API_KEY="your-api-key-here"
   
   # Windows (CMD)
   set OPENAI_API_KEY=your-api-key-here
   
   # Linux/Mac
   export OPENAI_API_KEY="your-api-key-here"
   ```
   
   - Option 3: Pass it as a command-line argument (see Usage)

## Usage

Basic usage:
```bash
python transcribe_audio.py <audio_file>
```

Example:
```bash
python transcribe_audio.py recording.mp3
```

This will create two files in the same directory as the input file:
- `recording_transcription.txt` - Full transcription
- `recording_summary.txt` - Summary of the transcription

### Command-line Options

- `--output-dir`: Specify a different directory for output files
  ```bash
  python transcribe_audio.py recording.mp3 --output-dir ./output
  ```

- `--model`: Choose a different GPT model for summarization (default: gpt-4o-mini)
  ```bash
  python transcribe_audio.py recording.mp3 --model gpt-4
  ```

- `--api-key`: Provide API key directly (if not using .env file or environment variable)
  ```bash
  python transcribe_audio.py recording.mp3 --api-key your-api-key
  ```

- `--chunk-duration`: Set chunk duration in minutes for large files (default: 20 minutes)
  ```bash
  python transcribe_audio.py long_audio.mp3 --chunk-duration 15
  ```
  
  **Note**: API key priority order: command-line argument > .env file > environment variable

### Supported Audio Formats

The script supports all audio formats that OpenAI Whisper API accepts, including:
- MP3
- MP4
- M4A
- WAV
- FLAC
- WebM
- And more

### Large File Handling

The OpenAI Whisper API has a **25MB file size limit**. For files exceeding this limit, the script automatically:

1. **Splits the audio file** into chunks (default: 20 minutes per chunk)
2. **Transcribes each chunk** separately
3. **Combines all transcriptions** into a single output file

The chunking process:
- Uses compressed MP3 format (64kbps) to ensure chunks stay under the size limit
- Processes chunks sequentially to avoid API rate limits
- Automatically cleans up temporary chunk files after processing
- Provides progress logging for each chunk

**Example for a 2-hour audio file:**
```bash
python transcribe_audio.py long_audio.m4a
# File will be automatically split into ~6 chunks of 20 minutes each
```

You can adjust the chunk duration with `--chunk-duration`:
```bash
python transcribe_audio.py long_audio.m4a --chunk-duration 15
# Creates 15-minute chunks instead
```

## Output Files

- `*_transcription.txt`: Contains the full transcription of the audio file
- `*_summary.txt`: Contains a concise summary of the transcription

## Architecture

The script performs the following steps:

1. **Audio Transcription**: Uses OpenAI Whisper API to convert audio to text
2. **Text Summarization**: Uses OpenAI GPT models to generate a summary of the transcription
3. **File Output**: Saves both transcription and summary as separate text files

## Logging

The script includes comprehensive logging to trace data flow:
- Info logs for each processing step
- Error logs for any issues encountered
- **ASCII Progress Bars**: Visual 0-100% progress indicators for:
  - Each individual chunk (estimated based on elapsed time)
  - Overall progress across all chunks
- **Real-time updates**: Progress bars update every 5 seconds during processing
- **Time tracking**: Displays elapsed time for each chunk and estimated time remaining
- **Chunk progress**: Clear indicators showing which chunk is being processed (e.g., "Processing chunk 1/7")

**Example Progress Bar Output:**
```
Chunk 1/7 Progress:
  [████████████████░░░░░░░░░░░░░░░░░░░░░░] 45.2%
  Elapsed: 5m 26s

Overall Progress (0/7 chunks completed):
  [████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 6.5%
```

## Error Handling

The script includes error handling for:
- Missing audio files
- Invalid API keys
- API errors during transcription or summarization
- File I/O errors
- Large file size detection and automatic chunking
- Temporary file cleanup

## Troubleshooting

### 500 Internal Server Error
If you encounter a 500 error when processing a file, it's likely because:
- The file exceeds the 25MB API limit (should be automatically handled by chunking)
- The API is experiencing temporary issues (the script will retry automatically)
- Network connectivity issues

### FFmpeg Not Found
If you get an error about FFmpeg not being found:
- Ensure FFmpeg is installed and available in your system PATH
- On Windows, you may need to restart your terminal after installing FFmpeg
- Verify installation: `ffmpeg -version`

## License

[Add your license here]

## Contributing

[Add contribution guidelines if needed]

