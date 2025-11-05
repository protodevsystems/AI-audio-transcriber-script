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
from pydub import AudioSegment
import tempfile
import math
import shutil
import time
import threading
import sys

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# OpenAI Whisper API file size limit (25MB)
MAX_FILE_SIZE_MB = 25
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def get_file_size_mb(file_path: str) -> float:
    """Get file size in megabytes."""
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 * 1024)


def split_audio_file(audio_path: str, chunk_duration_minutes: int = 20) -> list:
    """
    Split large audio file into chunks that are under the API size limit.
    
    Args:
        audio_path: Path to the audio file
        chunk_duration_minutes: Target duration per chunk in minutes
        
    Returns:
        List of paths to temporary chunk files
    """
    logger.info(f"Splitting audio file into chunks (target: {chunk_duration_minutes} minutes per chunk)")
    
    try:
        # Load audio file
        audio = AudioSegment.from_file(audio_path)
        duration_ms = len(audio)
        duration_minutes = duration_ms / (1000 * 60)
        
        logger.info(f"Audio duration: {duration_minutes:.2f} minutes ({duration_ms/1000:.2f} seconds)")
        
        # Calculate chunk duration in milliseconds
        chunk_duration_ms = chunk_duration_minutes * 60 * 1000
        
        # Calculate number of chunks needed
        num_chunks = math.ceil(duration_ms / chunk_duration_ms)
        logger.info(f"Creating {num_chunks} chunk(s)")
        
        chunk_files = []
        temp_dir = tempfile.mkdtemp()
        
        for i in range(num_chunks):
            start_ms = i * chunk_duration_ms
            end_ms = min((i + 1) * chunk_duration_ms, duration_ms)
            
            chunk = audio[start_ms:end_ms]
            chunk_file = os.path.join(temp_dir, f"chunk_{i+1:03d}.mp3")
            
            # Export as MP3 (compressed format to stay under size limit)
            chunk.export(chunk_file, format="mp3", bitrate="64k")
            
            chunk_size_mb = get_file_size_mb(chunk_file)
            logger.info(f"Created chunk {i+1}/{num_chunks}: {chunk_size_mb:.2f} MB ({start_ms/1000:.1f}s - {end_ms/1000:.1f}s)")
            
            chunk_files.append(chunk_file)
        
        return chunk_files, temp_dir
        
    except Exception as e:
        logger.error(f"Error splitting audio file: {str(e)}")
        raise


def create_progress_bar(percentage: float, width: int = 40) -> str:
    """Create an ASCII progress bar."""
    filled = int(width * percentage / 100)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {percentage:.1f}%"


def show_progress_indicator(chunk_num: int, total_chunks: int, stop_event: threading.Event, 
                           avg_chunk_time: float = None):
    """Show periodic progress messages with progress bars while transcription is in progress."""
    start_time = time.time()
    lines_printed = 0
    
    # ANSI escape codes
    UP = '\033[F'
    CLEAR_LINE = '\033[K'
    
    while not stop_event.is_set():
        elapsed = time.time() - start_time
        elapsed_min = int(elapsed // 60)
        elapsed_sec = int(elapsed % 60)
        
        # Calculate chunk progress (estimated based on average time or reasonable estimate)
        if avg_chunk_time is not None and avg_chunk_time > 0:
            # Estimate progress based on average chunk time
            estimated_chunk_progress = min(95, (elapsed / avg_chunk_time) * 100)
        else:
            # Use a logarithmic estimate for first chunk (starts fast, slows down)
            # For 20-minute chunks, assume 10-15 minutes average
            estimated_time = 12 * 60  # 12 minutes as default estimate
            estimated_chunk_progress = min(95, (elapsed / estimated_time) * 100)
        
        # Calculate overall progress
        completed_chunks = chunk_num - 1
        completed_progress = (completed_chunks / total_chunks) * 100
        current_chunk_progress = (estimated_chunk_progress / 100) * (1 / total_chunks) * 100
        overall_progress = completed_progress + current_chunk_progress
        
        # Create progress bars
        chunk_bar = create_progress_bar(estimated_chunk_progress)
        overall_bar = create_progress_bar(overall_progress)
        
        # Move cursor up to overwrite previous lines
        if lines_printed > 0:
            sys.stdout.write(UP * lines_printed)
        
        # Print updated progress bars
        output_lines = []
        output_lines.append(f"Chunk {chunk_num}/{total_chunks} Progress: {chunk_bar}")
        output_lines.append(f"  Elapsed: {elapsed_min}m {elapsed_sec}s")
        output_lines.append(f"Overall Progress ({completed_chunks}/{total_chunks} chunks): {overall_bar}")
        output_lines.append("")  # Empty line at end
        
        for line in output_lines:
            sys.stdout.write(CLEAR_LINE + line + '\n')
        
        sys.stdout.flush()
        lines_printed = len(output_lines)
        
        # Wait for 2 seconds (more frequent updates) or until stopped
        if stop_event.wait(2):
            break
    
    # Clear the progress lines when done
    if lines_printed > 0:
        sys.stdout.write(UP * lines_printed)
        for _ in range(lines_printed):
            sys.stdout.write(CLEAR_LINE + '\n')
        sys.stdout.flush()


def transcribe_audio(client: OpenAI, audio_path: str, chunk_duration_minutes: int = 20) -> str:
    """
    Transcribe audio file using OpenAI Whisper API.
    Handles large files by splitting them into chunks if necessary.
    
    Args:
        client: OpenAI client instance
        audio_path: Path to the audio file
        chunk_duration_minutes: Duration per chunk in minutes for large files
        
    Returns:
        Transcribed text
    """
    logger.info(f"Starting transcription of {audio_path}")
    
    file_size_mb = get_file_size_mb(audio_path)
    logger.info(f"File size: {file_size_mb:.2f} MB")
    
    try:
        # Check if file exceeds size limit
        if file_size_mb > MAX_FILE_SIZE_MB:
            logger.warning(f"File size ({file_size_mb:.2f} MB) exceeds API limit ({MAX_FILE_SIZE_MB} MB)")
            logger.info(f"Splitting file into chunks ({chunk_duration_minutes} minutes per chunk)...")
            
            # Split audio into chunks
            chunk_files, temp_dir = split_audio_file(audio_path, chunk_duration_minutes)
            
            all_transcripts = []
            
            try:
                # Transcribe each chunk
                chunk_times = []
                avg_chunk_time = None
                
                for i, chunk_file in enumerate(chunk_files, 1):
                    logger.info("")
                    logger.info("=" * 60)
                    logger.info(f"Processing chunk {i}/{len(chunk_files)}")
                    logger.info("=" * 60)
                    chunk_size_mb = get_file_size_mb(chunk_file)
                    logger.info(f"Chunk {i} size: {chunk_size_mb:.2f} MB")
                    logger.info("")
                    
                    # Start progress indicator with average time from previous chunks
                    stop_progress = threading.Event()
                    progress_thread = threading.Thread(
                        target=show_progress_indicator,
                        args=(i, len(chunk_files), stop_progress, avg_chunk_time),
                        daemon=True
                    )
                    progress_thread.start()
                    
                    chunk_start_time = time.time()
                    try:
                        logger.info(f"Sending chunk {i} to OpenAI API...")
                        logger.info("")
                        with open(chunk_file, "rb") as audio_file:
                            transcript = client.audio.transcriptions.create(
                                model="whisper-1",
                                file=audio_file,
                                response_format="text"
                            )
                        
                        # Stop progress indicator
                        stop_progress.set()
                        progress_thread.join(timeout=2)
                        
                        chunk_elapsed = time.time() - chunk_start_time
                        chunk_times.append(chunk_elapsed)
                        avg_chunk_time = sum(chunk_times) / len(chunk_times)
                        
                        chunk_min = int(chunk_elapsed // 60)
                        chunk_sec = int(chunk_elapsed % 60)
                        
                        all_transcripts.append(transcript)
                        
                        # Show completion with 100% progress bars
                        logger.info("")
                        logger.info("=" * 60)
                        logger.info(f"✓ Chunk {i}/{len(chunk_files)} COMPLETED")
                        logger.info("=" * 60)
                        logger.info(f"Chunk Progress: {create_progress_bar(100.0)}")
                        logger.info(f"Time taken: {chunk_min}m {chunk_sec}s")
                        logger.info(f"Transcription length: {len(transcript)} characters")
                        
                        # Calculate overall progress
                        overall_progress = (i / len(chunk_files)) * 100
                        logger.info(f"Overall Progress: {create_progress_bar(overall_progress)} ({i}/{len(chunk_files)} chunks)")
                        
                        # Calculate estimated time remaining
                        if len(chunk_times) > 0:
                            remaining_chunks = len(chunk_files) - i
                            estimated_remaining = avg_chunk_time * remaining_chunks
                            est_min = int(estimated_remaining // 60)
                            est_sec = int(estimated_remaining % 60)
                            if remaining_chunks > 0:
                                logger.info(f"Estimated time remaining: ~{est_min}m {est_sec}s ({remaining_chunks} chunk(s) left)")
                        logger.info("")
                        
                    except Exception as e:
                        stop_progress.set()
                        progress_thread.join(timeout=2)
                        logger.error(f"Error transcribing chunk {i}: {str(e)}")
                        raise
                
                # Combine all transcripts
                full_transcript = "\n\n".join(all_transcripts)
                logger.info("")
                logger.info("=" * 60)
                logger.info("ALL CHUNKS COMPLETED!")
                logger.info("=" * 60)
                logger.info(f"Overall Progress: {create_progress_bar(100.0)}")
                logger.info(f"Total transcription length: {len(full_transcript)} characters")
                logger.info(f"Total chunks processed: {len(chunk_files)}")
                logger.info("")
                
                return full_transcript
                
            finally:
                # Clean up temporary files
                logger.info("Cleaning up temporary chunk files...")
                try:
                    shutil.rmtree(temp_dir)
                    logger.info("Temporary files cleaned up")
                except Exception as e:
                    logger.warning(f"Error cleaning up temp files: {str(e)}")
        else:
            # File is small enough, process directly
            logger.info("File is under size limit, processing directly...")
            logger.info("")
            
            # Start progress indicator
            stop_progress = threading.Event()
            progress_thread = threading.Thread(
                target=show_progress_indicator,
                args=(1, 1, stop_progress, None),
                daemon=True
            )
            progress_thread.start()
            
            start_time = time.time()
            try:
                logger.info("Sending file to OpenAI API...")
                logger.info("")
                with open(audio_path, "rb") as audio_file:
                    transcript = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=audio_file,
                        response_format="text"
                    )
                
                # Stop progress indicator
                stop_progress.set()
                progress_thread.join(timeout=2)
                
                elapsed = time.time() - start_time
                elapsed_min = int(elapsed // 60)
                elapsed_sec = int(elapsed % 60)
                
                logger.info("")
                logger.info("=" * 60)
                logger.info("✓ TRANSCRIPTION COMPLETED")
                logger.info("=" * 60)
                logger.info(f"Progress: {create_progress_bar(100.0)}")
                logger.info(f"Time taken: {elapsed_min}m {elapsed_sec}s")
                logger.info(f"Transcription length: {len(transcript)} characters")
                logger.info("")
                return transcript
                
            except Exception as e:
                stop_progress.set()
                progress_thread.join(timeout=2)
                raise
            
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
    parser.add_argument(
        "--chunk-duration",
        type=int,
        default=20,
        help="Duration per chunk in minutes for large files (default: 20 minutes)"
    )
    
    args = parser.parse_args()
    
    # Validate audio file exists
    audio_path = Path(args.audio_file)
    if not audio_path.exists():
        logger.error(f"Audio file not found: {audio_path}")
        sys.exit(1)
    
    # Check file size
    file_size_mb = get_file_size_mb(str(audio_path))
    logger.info(f"Processing audio file: {audio_path}")
    logger.info(f"File size: {file_size_mb:.2f} MB")
    
    if file_size_mb > MAX_FILE_SIZE_MB:
        logger.info(f"File exceeds API limit ({MAX_FILE_SIZE_MB} MB). Will be automatically split into chunks.")
    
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
        transcription = transcribe_audio(client, str(audio_path), args.chunk_duration)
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

