# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Audio helpers: duration probing and ffmpeg mute/cut.

Split verbatim from the old functions.py (audio concern). No GUI imports.
"""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


# Gets the duration of the audio
def get_audio_duration(file_path: str) -> float | None:
    """Return audio duration in seconds.

    Tries `ffprobe` first; if it's unavailable, falls back to using the
    `ffmpeg` binary (from imageio-ffmpeg) and parses the stderr for a
    Duration: HH:MM:SS.micro output.
    """
    try:
        # Prefer ffprobe if available
        cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', file_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except FileNotFoundError:
        # ffprobe not present, fall through to ffmpeg parsing
        pass
    except subprocess.CalledProcessError:
        # ffprobe present but failed for this file, try ffmpeg parsing
        pass

    # Fallback: use ffmpeg and parse stderr for Duration: HH:MM:SS
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = 'ffmpeg'

    try:
        proc = subprocess.run([ffmpeg_exe, '-i', file_path], capture_output=True, text=True)
        stderr = proc.stderr or ''
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if m:
            h, mm, ss = m.groups()
            return float(int(h) * 3600 + int(mm) * 60 + float(ss))
        return None
    except Exception as e:
        print(f"Error: Could not get duration for {file_path} - {e}")
        return None


# The beating heart of my code. Takes the input file, output path(I know it says file, just trust),
# the word level mutes, and segment level mutes, and runs them all through ffmpeg to cut the file accordingly
def mute_words(input_file: str, output_file: str, words_to_mute: list, segments_to_mute: list) -> bool:
    if not words_to_mute and not segments_to_mute:
        try:
            shutil.copy(input_file, output_file)
            return True
        except Exception as e:
            print(f"Error: Failed to copy clean audio file: {e}")
            return False

    all_segments = [(float(w.start), float(w.end)) for w in words_to_mute]
    all_segments.extend([(float(s.start), float(s.end)) for s in segments_to_mute])

    if not all_segments:
        try:
            shutil.copy(input_file, output_file)
            return True
        except Exception as e:
            print(f"Error: Failed to copy audio file: {e}")
            return False

    all_segments.sort()
    merged = []
    for start, end in all_segments:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    duration = get_audio_duration(input_file)
    if duration is None:
        print(f"Error: Could not process {input_file} - unable to get audio duration")
        return False

    segments_to_keep = []
    current_pos = 0.0

    for start, end in merged:
        if current_pos < start:
            segments_to_keep.append((current_pos, start))
        current_pos = max(current_pos, end)

    if current_pos < duration:
        segments_to_keep.append((current_pos, duration))

    # Bounds checking: ensure all segment times are within audio duration
    # Add small epsilon for floating-point precision issues
    epsilon = 0.001
    segments_to_keep = [(max(0, start), min(duration, end)) for start, end in segments_to_keep]
    segments_to_keep = [(start, end) for start, end in segments_to_keep if end - start > epsilon]

    if not segments_to_keep:
        print("All audio removed, creating silent file")
        try:
            result = subprocess.run(['ffmpeg', '-y', '-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono', '-t', '0.1', output_file], capture_output=True, text=True, check=True)
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                return True
            else:
                print(f"Error: Failed to create silent audio file for {output_file}")
                return False
        except subprocess.CalledProcessError as e:
            print(f"Error: ffmpeg failed to create silent file: {e.stderr}")
            return False

    with tempfile.TemporaryDirectory() as temp_dir:
        file_ext = Path(input_file).suffix
        segment_files = []

        try:
            # Use imageio-ffmpeg binary if available to ensure ffmpeg executable is found
            try:
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_exe = 'ffmpeg'
            for i, (start, end) in enumerate(segments_to_keep):
                segment_file = os.path.join(temp_dir, f"segment_{i}{file_ext}")
                segment_files.append(segment_file)
                duration_segment = end - start
                cmd = [ffmpeg_exe, '-y', '-i', input_file, '-ss', str(start), '-t', str(duration_segment), '-vn', '-c:a', 'copy', segment_file]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"Error: Failed to extract segment {i} from {input_file}:\n{result.stderr}")
                    return False
                if not os.path.exists(segment_file):
                    print(f"Error: Segment file {segment_file} was not created by ffmpeg")
                    return False

            if len(segment_files) == 1:
                try:
                    shutil.copy(segment_files[0], output_file)
                except Exception as e:
                    print(f"Error: Failed to copy single segment to output: {e}")
                    return False
            else:
                concat_file = os.path.join(temp_dir, "concat.txt")
                with open(concat_file, 'w') as f:
                    f.write('\n'.join(f"file '{seg}'" for seg in segment_files))

                cmd = [ffmpeg_exe, '-y', '-f', 'concat', '-safe', '0', '-i', concat_file, '-c:a', 'copy', '-map_metadata', '0', output_file]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"Error: Concatenation failed for {output_file}:\n{result.stderr}")
                    return False

            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                print(f"Output written to {output_file}")
                return True
            else:
                print(f"Error: Output file {output_file} was not created or is empty")
                return False
        except Exception as e:
            print(f"Error processing audio: {e}")
            return False
