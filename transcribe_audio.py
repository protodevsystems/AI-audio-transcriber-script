#!/usr/bin/env python3
"""
Audio Transcription and Summarization Script

This script accepts audio files in various formats (mp4, m4a, wav, etc.)
and produces both a transcription text file and a summary text file using OpenAI.
"""

import os
import sys
import argparse
from pathlib import Path
from openai import OpenAI
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def transcribe_audio(client: OpenAI, audio_path: str) -> str:
    """
    Transcribe audio file using OpenAI Whisper API.
    
    Args:
        client: OpenAI client instance
        audio_path: Path to the audio file
        
    Returns:
        Transcribed text
    """
    logger.info(f"Starting transcription of {audio_path}")
    
    try:
        with open(audio_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        logger.info("Transcription completed successfully")
        return transcript
    except Exception as e:
        logger.error(f"Error during transcription: {str(e)}")
        raise


def summarize_text(client: OpenAI, text: str, model: str = "gpt-4o-mini") -> str:
    """
    Summarize transcribed text using OpenAI GPT model.
    
    Args:
        client: OpenAI client instance
        text: Text to summarize
        model: GPT model to use for summarization
        
    Returns:
        Summary text
    """
    logger.info(f"Starting summarization using {model}")
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant that creates concise and informative summaries of transcribed audio content."
                },
                {
                    "role": "user",
                    "content": f"Please provide a clear and concise summary of the following transcription:\n\n{text}"
                }
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        summary = response.choices[0].message.content
        logger.info("Summarization completed successfully")
        return summary
    except Exception as e:
        logger.error(f"Error during summarization: {str(e)}")
        raise


def save_text_file(file_path: str, content: str) -> None:
    """
    Save text content to a file.
    
    Args:
        file_path: Path where to save the file
        content: Text content to save
    """
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Saved text file: {file_path}")
    except Exception as e:
        logger.error(f"Error saving file {file_path}: {str(e)}")
        raise


def main():
    """Main function to process audio file and generate transcription and summary."""
    parser = argparse.ArgumentParser(
        description="Transcribe audio files and generate summaries using OpenAI"
    )
    parser.add_argument(
        "audio_file",
        type=str,
        help="Path to the audio file (supports mp4, m4a, wav, mp3, etc.)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save output files (default: same as input file)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use for summarization (default: gpt-4o-mini)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key (default: uses OPENAI_API_KEY from .env file or environment variable)"
    )
    
    args = parser.parse_args()
    
    # Validate audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        logger.error(f"Audio file not found: {audio_path}")
        sys.exit(1)
    
    logger.info(f"Processing audio file: {audio_path}")
    
    # Get API key (priority: command-line arg > .env file > environment variable)
    api_key = args.api_key or os.getenv("OPENAI_API_KEY") or os.getenv("OPENAPI_KEY")
    if not api_key:
        logger.error("OpenAI API key not found. Set OPENAI_API_KEY in .env file, environment variable, or use --api-key flag")
        sys.exit(1)
    
    # Initialize OpenAI client
    logger.info("Initializing OpenAI client")
    client = OpenAI(api_key=api_key)
    
    # Determine output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = audio_path.parent
    
    # Generate base output filename
    base_name = audio_path.stem
    transcription_file = output_dir / f"{base_name}_transcription.txt"
    summary_file = output_dir / f"{base_name}_summary.txt"
    
    try:
        # Step 1: Transcribe audio
        logger.info("Step 1: Transcribing audio...")
        transcription = transcribe_audio(client, str(audio_path))
        logger.info(f"Transcription length: {len(transcription)} characters")
        
        # Save transcription
        save_text_file(str(transcription_file), transcription)
        
        # Step 2: Summarize transcription
        logger.info("Step 2: Generating summary...")
        summary = summarize_text(client, transcription, args.model)
        logger.info(f"Summary length: {len(summary)} characters")
        
        # Save summary
        save_text_file(str(summary_file), summary)
        
        logger.info("=" * 50)
        logger.info("Processing completed successfully!")
        logger.info(f"Transcription saved to: {transcription_file}")
        logger.info(f"Summary saved to: {summary_file}")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

