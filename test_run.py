import argparse
import json
from pathlib import Path

from enhanced_detoxify import EnhancedDetoxify


def format_analysis_result(result: dict) -> str:
    """Format analysis result for readable console output."""
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("TOXICITY ANALYSIS RESULT")
    lines.append("=" * 70)
    
    # Input and language detection
    lines.append(f"\n📝 Input Text: {result['input_text'][:100]}")
    lines.append(f"🌐 Language Path: {result['language_path']}")
    
    # Hinglish specific info
    if result['language_path'] == 'hinglish_to_english':
        lines.append(f"\n🔤 Translated to English: {result['translated_text']}")
        lines.append("\n📋 Word Mappings:")
        for mapping in result['word_mappings']:
            lines.append(f"   {mapping['source_word']:20} → {mapping['english_word']}")
    
    # Toxicity scores
    lines.append("\n" + "-" * 70)
    lines.append("TOXICITY SCORES (0.0 - 1.0)")
    lines.append("-" * 70)
    for label, score in result['class_scores'].items():
        bar_length = int(score * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        lines.append(f"  {label:20} {score:6.4f} │{bar}│")
    
    # Overall assessment
    lines.append("\n" + "-" * 70)
    lines.append("OVERALL ASSESSMENT")
    lines.append("-" * 70)
    
    severity = result['severity_score_0_to_100']
    is_toxic = result['is_toxic']
    toxicity_prob = result['toxicity_probability']
    
    # Color/emoji based on severity - 3-tier system
    if severity >= 67:
        severity_level = "🔴 HIGH TOXIC"
    elif severity >= 34:
        severity_level = "🟠 MODERATE TOXIC"
    else:
        severity_level = "🟡 LOW TOXIC"
    
    lines.append(f"  Severity Score (0-100): {severity:6.2f} {severity_level}")
    lines.append(f"  Toxicity Probability: {toxicity_prob:6.4f}")
    lines.append(f"  Classification: {'TOXIC ⚠️' if is_toxic else 'NON-TOXIC ✓'}")
    
    # Most toxic word
    lines.append("\n" + "-" * 70)
    lines.append("MOST TOXIC WORD")
    lines.append("-" * 70)
    most_toxic_word = result['most_toxic_word']
    word_impact = result['word_toxicity_impact']
    
    if most_toxic_word:
        lines.append(f"  Word: '{most_toxic_word}'")
        lines.append(f"  Toxicity Impact: {word_impact:6.4f}")
    else:
        lines.append("  No significantly toxic words detected.")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enhanced Toxicity Analyzer with Hinglish Support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_run.py                          # Use defaults (unbiased model, CPU)
  python test_run.py --model_name multilingual --device cuda  # Use GPU & multilingual model
  python test_run.py --calibration_limit 1000 --eval_limit 1000  # Use more data
        """
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default="tests/dummy_data/jigsaw-toxic-comment-classification-challenge/train.csv",
        help="Path to Jigsaw train.csv used for calibration.",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="tests/dummy_data/jigsaw-toxic-comment-classification-challenge/test.csv",
        help="Path to Jigsaw test.csv used for evaluation.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="unbiased",
        choices=["original", "unbiased", "multilingual", "original-small", "unbiased-small"],
        help="Detoxify model to load.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="torch device name, for example cpu or cuda.",
    )
    parser.add_argument(
        "--calibration_limit",
        type=int,
        default=500,
        help="Max rows used from training CSV for quick calibration.",
    )
    parser.add_argument(
        "--eval_limit",
        type=int,
        default=500,
        help="Max rows used from test CSV for quick evaluation.",
    )
    parser.add_argument(
        "--use_split",
        action="store_true",
        help="Split train_csv into train/test and evaluate on the held-out portion.",
    )
    parser.add_argument(
        "--split_ratio",
        type=float,
        default=0.2,
        help="Test split ratio when using --use_split.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for train/test split.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of formatted text.",
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🛡️  ENHANCED TOXICITY ANALYZER WITH HINGLISH SUPPORT")
    print("=" * 70)
    print(f"Model: {args.model_name} | Device: {args.device}")
    print("=" * 70)

    analyzer = EnhancedDetoxify(model_type=args.model_name, device=args.device)

    train_path = Path(args.train_csv)
    test_path = Path(args.test_csv)

    # Calibration phase
    print("\n📊 CALIBRATION PHASE")
    print("-" * 70)
    if train_path.exists():
        print(f"Loading training data from: {train_path}")
        analyzer.calibrate_on_jigsaw(str(train_path), limit_rows=args.calibration_limit)
        print("\n✅ Calibration Complete!")
    else:
        print(f"⚠️  Train CSV not found: {train_path}")

    # Evaluation phase
    print("\n📈 EVALUATION PHASE")
    print("-" * 70)
    if args.use_split:
        if train_path.exists():
            print(f"Using train/test split on: {train_path}")
            analyzer.calibrate_on_jigsaw_split(
                str(train_path),
                test_ratio=args.split_ratio,
                limit_rows=args.calibration_limit,
                seed=args.random_seed,
            )
            print("\n✅ Split evaluation complete!")
        else:
            print(f"⚠️  Train CSV not found for split mode: {train_path}")
    else:
        if test_path.exists():
            print(f"Loading test data from: {test_path}")
            analyzer.evaluate_on_jigsaw(str(test_path), limit_rows=args.eval_limit)
            print("\n✅ Evaluation Complete!")
        else:
            print(f"⚠️  Test CSV not found: {test_path}")

    # Interactive analysis phase
    print("\n" + "=" * 70)
    print("🚀 INTERACTIVE ANALYSIS")
    print("=" * 70)
    print("\nEnter comments to analyze for toxicity.")
    print("Type 'exit' to quit. Type 'help' for more commands.")
    print("-" * 70)
    
    comment_count = 0
    while True:
        text = input("\n📝 Enter comment (or 'exit'): ").strip()
        
        if text.lower() == "exit":
            print("\n👋 Thank you for using the Toxicity Analyzer. Goodbye!")
            break
        
        if text.lower() == "help":
            print("\nAvailable commands:")
            print("  exit              - Exit the program")
            print("  help              - Show this help message")
            print("  clear             - Clear console (platform-specific)")
            print("\nOtherwise, enter any comment to analyze.")
            continue
        
        if text.lower() == "clear":
            import os
            os.system('cls' if os.name == 'nt' else 'clear')
            continue
        
        if not text:
            print("⚠️  Please enter a non-empty comment.")
            continue

        comment_count += 1
        result = analyzer.analyze_comment(text)
        
        if args.json:
            print("\n--- Raw JSON Output ---")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(format_analysis_result(result))
    
    print(f"\n📊 Session Summary: Analyzed {comment_count} comment(s)")


if __name__ == "__main__":
    main()
