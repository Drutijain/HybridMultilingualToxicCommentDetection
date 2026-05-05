import argparse
import json
import random
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple

from enhanced_detoxify import EnhancedDetoxify


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], title: str = 'Confusion Matrix'):
    """Plot confusion matrix using matplotlib."""
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Add text annotations
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plt.gcf()


def plot_metrics_comparison(train_metrics: Dict, test_metrics: Dict, title: str = "Training vs Test Metrics"):
    """Plot comparison of training and test metrics."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    train_values = [train_metrics[m] for m in metrics]
    test_values = [test_metrics[m] for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, train_values, width, label='Training', alpha=0.8)
    bars2 = ax.bar(x + width/2, test_values, width, label='Test', alpha=0.8)

    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')

    plt.ylim(0, 1.0)
    plt.tight_layout()
    return fig


def calculate_detailed_metrics(y_true: List[int], y_pred: List[float], threshold: float) -> Dict:
    """Calculate detailed classification metrics."""
    # Convert predictions to binary
    y_pred_binary = [1 if pred >= threshold else 0 for pred in y_pred]

    # Basic metrics
    tp = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred_binary) if t == 1 and p == 0)

    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Specificity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # Balanced accuracy
    balanced_accuracy = (recall + specificity) / 2

    return {
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'specificity': round(specificity, 4),
        'balanced_accuracy': round(balanced_accuracy, 4),
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'threshold': round(threshold, 4)
    }


def save_results_to_file(results: Dict, output_file: str):
    """Save results to JSON file."""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to: {output_file}")


def print_detailed_report(results: Dict):
    """Print detailed training and evaluation report."""
    print("\n" + "=" * 80)
    print("🎯 ENHANCED DETOXIFY TRAINING & EVALUATION REPORT")
    print("=" * 80)

    print(f"\n📊 DATASET INFO")
    print("-" * 40)
    print(f"Total samples: {results['dataset_info']['total_samples']}")
    print(f"Training samples: {results['dataset_info']['train_samples']}")
    print(f"Test samples: {results['dataset_info']['test_samples']}")
    print(f"Split ratio: {results['dataset_info']['split_ratio']}")

    print(f"\n🎯 CALIBRATION RESULTS")
    print("-" * 40)
    calib = results['calibration']
    print(f"Optimal threshold: {calib['best_threshold']}")
    print(f"Training accuracy: {calib['train_accuracy']:.4f}")
    print(f"Calibration bias: {calib['calibration_bias']}")

    print(f"\n📈 TRAINING METRICS")
    print("-" * 40)
    train = results['training_metrics']
    print(f"Samples: {train['rows_used']}")
    print(f"Accuracy: {train['accuracy']:.4f}")
    print(f"Precision: {train['precision']:.4f}")
    print(f"Recall: {train['recall']:.4f}")
    print(f"F1-Score: {train['f1']:.4f}")
    print(f"Specificity: {train['specificity']:.4f}")
    print(f"Balanced Accuracy: {train['balanced_accuracy']:.4f}")

    print(f"\n🧪 TEST METRICS")
    print("-" * 40)
    test = results['test_metrics']
    print(f"Samples: {test['rows_used']}")
    print(f"Accuracy: {test['accuracy']:.4f}")
    print(f"Precision: {test['precision']:.4f}")
    print(f"Recall: {test['recall']:.4f}")
    print(f"F1-Score: {test['f1']:.4f}")
    print(f"Specificity: {test['specificity']:.4f}")
    print(f"Balanced Accuracy: {test['balanced_accuracy']:.4f}")

    print(f"\n📊 CONFUSION MATRIX (Test Set)")
    print("-" * 40)
    cm = results['confusion_matrix']
    print(f"True Positives: {cm['tp']}")
    print(f"True Negatives: {cm['tn']}")
    print(f"False Positives: {cm['fp']}")
    print(f"False Negatives: {cm['fn']}")

    if results.get('plots_saved'):
        print(f"\n📊 PLOTS SAVED")
        print("-" * 40)
        for plot_file in results['plots_saved']:
            print(f"✓ {plot_file}")


def split_rows(rows: List[Tuple[str, Dict[str, int]]], split_ratio: float, seed: int) -> Tuple[List[Tuple[str, Dict[str, int]]], List[Tuple[str, Dict[str, int]]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    split_index = max(1, int(len(shuffled) * (1.0 - split_ratio)))
    return shuffled[:split_index], shuffled[split_index:]


def compute_metrics_from_rows(analyzer: EnhancedDetoxify, rows: List[Tuple[str, Dict[str, int]]], threshold: float) -> Dict:
    y_true: List[int] = []
    y_pred: List[float] = []
    for comment, labels in rows:
        pred_scores = analyzer._predict_scores(comment)
        y_pred.append(analyzer.toxicity_probability(pred_scores, text=comment))
        y_true.append(1 if max(labels.values()) > 0 else 0)

    metrics = calculate_detailed_metrics(y_true, y_pred, threshold)
    metrics["rows_used"] = len(y_true)
    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Train and Evaluate Enhanced Detoxify Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_evaluate.py                          # Use defaults
  python train_evaluate.py --model_name multilingual --create_plots
  python train_evaluate.py --train_limit 5000 --test_limit 2000 --output_file results.json
        """
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default="tests/dummy_data/jigsaw-toxic-comment-classification-challenge/train.csv",
        help="Path to Jigsaw train.csv used for training.",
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
        "--train_limit",
        type=int,
        default=2000,
        help="Max rows used from training CSV.",
    )
    parser.add_argument(
        "--test_limit",
        type=int,
        default=1000,
        help="Max rows used from test CSV.",
    )
    parser.add_argument(
        "--split_ratio",
        type=float,
        default=0.2,
        help="Test split ratio when using train/test split.",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for train/test split.",
    )
    parser.add_argument(
        "--use_split",
        action="store_true",
        help="Use a train/test split from train_csv rather than separate test_csv evaluation.",
    )
    parser.add_argument(
        "--create_plots",
        action="store_true",
        help="Create and save plots for metrics comparison and confusion matrix.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="training_results.json",
        help="Output file to save results (JSON format).",
    )
    parser.add_argument(
        "--plots_dir",
        type=str,
        default="plots",
        help="Directory to save plots.",
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("🚀 ENHANCED DETOXIFY MODEL TRAINING & EVALUATION")
    print("=" * 80)
    print(f"Model: {args.model_name} | Device: {args.device}")
    print("=" * 80)

    analyzer = EnhancedDetoxify(model_type=args.model_name, device=args.device)
    train_path = Path(args.train_csv)
    test_path = Path(args.test_csv)

    results = {
        "model_config": {
            "model_name": args.model_name,
            "device": args.device,
            "train_limit": args.train_limit,
            "test_limit": args.test_limit,
            "split_ratio": args.split_ratio,
            "random_seed": args.random_seed
        }
    }

    print("\n📊 TRAINING/CALIBRATION PHASE")
    print("-" * 50)

    if not train_path.exists():
        print(f"❌ Train CSV not found: {train_path}")
        return

    train_rows = analyzer._load_jigsaw_rows(str(train_path), require_labels=True, limit_rows=args.train_limit)
    if not train_rows:
        print(f"❌ No labeled training rows found in: {train_path}")
        return

    if args.use_split:
        print(f"Using train/test split on: {train_path}")
        train_split_rows, test_split_rows = split_rows(train_rows, args.split_ratio, args.random_seed)
        split_stats = analyzer.calibrate_on_jigsaw_split(
            str(train_path),
            test_ratio=args.split_ratio,
            limit_rows=args.train_limit,
            seed=args.random_seed,
        )

        results["dataset_info"] = {
            "total_samples": split_stats["rows_total"],
            "train_samples": split_stats["train_rows"],
            "test_samples": split_stats["test_rows"],
            "split_ratio": split_stats["split_ratio"]
        }

        results["calibration"] = {
            "best_threshold": split_stats["train_stats"]["best_threshold"],
            "train_accuracy": split_stats["train_stats"]["train_accuracy"],
            "calibration_bias": split_stats["train_stats"]["calibration_bias"]
        }

        results["training_metrics"] = compute_metrics_from_rows(analyzer, train_split_rows, analyzer.calibrated_threshold)
        results["test_metrics"] = compute_metrics_from_rows(analyzer, test_split_rows, analyzer.calibrated_threshold)

        y_pred_binary = [1 if pred >= analyzer.calibrated_threshold else 0 for pred in [
            analyzer.toxicity_probability(analyzer._predict_scores(comment), text=comment)
            for comment, _ in test_split_rows
        ]]
        y_true_binary = [1 if max(labels.values()) > 0 else 0 for _, labels in test_split_rows]
        tp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1)
        tn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0)
        fp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0)
        results["confusion_matrix"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}

    else:
        print(f"Calibrating on training data: {train_path}")
        calib_stats = analyzer.calibrate_on_jigsaw(str(train_path), limit_rows=args.train_limit)

        results["dataset_info"] = {
            "total_samples": len(train_rows),
            "train_samples": len(train_rows),
            "test_samples": 0,
            "split_ratio": 0.0
        }

        results["calibration"] = {
            "best_threshold": calib_stats["best_threshold"],
            "train_accuracy": calib_stats["train_accuracy"],
            "calibration_bias": calib_stats["calibration_bias"]
        }

        results["training_metrics"] = compute_metrics_from_rows(analyzer, train_rows, analyzer.calibrated_threshold)

        if test_path.exists():
            print(f"Evaluating on test data: {test_path}")
            test_rows = analyzer._load_jigsaw_rows(str(test_path), require_labels=True, limit_rows=args.test_limit)
            if test_rows:
                results["test_metrics"] = compute_metrics_from_rows(analyzer, test_rows, analyzer.calibrated_threshold)
                y_pred_binary = [1 if pred >= analyzer.calibrated_threshold else 0 for pred in [
                    analyzer.toxicity_probability(analyzer._predict_scores(comment), text=comment)
                    for comment, _ in test_rows
                ]]
                y_true_binary = [1 if max(labels.values()) > 0 else 0 for _, labels in test_rows]
                tp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 1)
                tn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 0)
                fp = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 0 and p == 1)
                fn = sum(1 for t, p in zip(y_true_binary, y_pred_binary) if t == 1 and p == 0)
                results["confusion_matrix"] = {"tp": tp, "tn": tn, "fp": fp, "fn": fn}
                results["dataset_info"]["test_samples"] = len(test_rows)
            else:
                print(f"⚠️  No labeled test rows found in: {test_path}")
        else:
            print(f"⚠️  Test CSV not found: {test_path}")

    print("✅ Training and evaluation complete!")

    if args.create_plots and "training_metrics" in results and "test_metrics" in results:
        print("\n📊 GENERATING PLOTS")
        print("-" * 50)

        plots_dir = Path(args.plots_dir)
        plots_dir.mkdir(exist_ok=True)
        saved_plots = []

        fig = plot_metrics_comparison(
            results["training_metrics"],
            results["test_metrics"],
            "Enhanced Detoxify: Training vs Test Performance"
        )
        plot_file = plots_dir / "metrics_comparison.png"
        fig.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        saved_plots.append(str(plot_file))
        print(f"✓ Saved metrics comparison plot: {plot_file}")

        if "confusion_matrix" in results:
            cm = np.array([[results["confusion_matrix"]["tn"], results["confusion_matrix"]["fp"]],
                          [results["confusion_matrix"]["fn"], results["confusion_matrix"]["tp"]]])
            fig = plot_confusion_matrix(cm, ["Non-Toxic", "Toxic"], "Enhanced Detoxify Confusion Matrix")
            plot_file = plots_dir / "confusion_matrix.png"
            fig.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close(fig)
            saved_plots.append(str(plot_file))
            print(f"✓ Saved confusion matrix plot: {plot_file}")

        results["plots_saved"] = saved_plots

    save_results_to_file(results, args.output_file)
    print_detailed_report(results)
    print(f"\n🎉 Results saved to: {args.output_file}")


if __name__ == "__main__":
    main()