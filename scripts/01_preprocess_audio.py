"""
Script to preprocess classroom audio files
Usage: python scripts/01_preprocess_audio.py --input data/raw/class.wav --output data/preprocessed/
"""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.preprocessing.audio_pipeline import AudioPreprocessingPipeline

def main():
    parser = argparse.ArgumentParser(description='Preprocess classroom audio')
    parser.add_argument('--input', required=True, help='Input audio file or directory')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--config', default='configs/preprocessing_config.yaml',
                       help='Config file path')
    parser.add_argument('--batch', action='store_true',
                       help='Process all files in input directory')
    args = parser.parse_args()
    
    # Load config
    config = Config(args.config)
    
    # Initialize pipeline
    pipeline = AudioPreprocessingPipeline(config)
    
    # Process
    if args.batch:
        print(f"Processing batch from: {args.input}")
        pipeline.process_batch(args.input, args.output)
    else:
        print(f"Processing: {args.input}")
        output_file = Path(args.output) / f"{Path(args.input).stem}_processed.wav"
        pipeline.process(args.input, str(output_file))
    
    print("\n✓ Preprocessing complete!")

if __name__ == '__main__':
    main()