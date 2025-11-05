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

3. Set up your OpenAI API key:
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
- Progress indicators throughout execution

## Error Handling

The script includes error handling for:
- Missing audio files
- Invalid API keys
- API errors during transcription or summarization
- File I/O errors

## License

[Add your license here]

## Contributing

[Add contribution guidelines if needed]

