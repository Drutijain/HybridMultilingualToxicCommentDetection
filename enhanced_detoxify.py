import csv
import json
import math
import random
import re
import string
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib import error, request

from detoxify import Detoxify


JIGSAW_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
STANDARDIZED_LABELS = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]


HINGLISH_TO_ENGLISH = {
    "tu": "you",
    "tum": "you",
    "aap": "you",
    "mai": "i",
    "main": "i",
    "mera": "my",
    "teri": "your",
    "tera": "your",
    "ye": "this",
    "yah": "this",
    "hai": "is",
    "ho": "are",
    "tha": "was",
    "thi": "was",
    "kya": "what",
    "kyun": "why",
    "mat": "dont",
    "nahi": "not",
    "na": "not",
    "nahin": "not",
    "bekaar": "useless",
    "bakwas": "nonsense",
    "ganda": "dirty",
    "ghatiya": "worst",
    "bewakoof": "idiot",
    "pagal": "crazy",
    "saala": "bastard",
    "harami": "bastard",
    "chutiya": "idiot",
    "madarchod": "motherfucker",
    "bhenchod": "sisterfucker",
}


class EnhancedDetoxify:
    """Enhancements around Detoxify for severity, token highlighting, and Hinglish support."""

    def __init__(self, model_type: str = "unbiased", device: str = "cpu"):
        self.model_type = model_type
        self.model = Detoxify(model_type=model_type, device=device)
        # Conservative weights to reduce false positives
        self.severity_weights = {
            "toxicity": 0.35,
            "severe_toxicity": 0.30,
            "obscene": 0.12,
            "threat": 0.12,
            "insult": 0.08,
            "identity_attack": 0.03,
        }
        self.calibrated_threshold = 0.50
        self.calibration_bias = 0.0
        # Negation words that flip the meaning
        self.negation_words = {"not", "no", "never", "neither", "nobody", "nothing", 
                              "dont", "doesn't", "didn't", "isn't", "aren't", "wasn't", 
                              "weren't", "haven't", "hasn't", "hadn't", "won't", 
                              "wouldn't", "shouldn't", "can't", "couldn't", "nope", "nah",
                              "nahi", "na", "nahin", "mat"}

    @staticmethod
    def _normalize_scores(raw_scores: Dict[str, float]) -> Dict[str, float]:
        return {key: float(value) for key, value in raw_scores.items()}

    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)

    @staticmethod
    def _clean_word(word: str) -> str:
        return word.strip(string.punctuation).lower()

    def _has_negation_near_toxic(self, text: str) -> bool:
        """Check if text contains negation near toxic words (within 2-3 words before or after)."""
        text_lower = text.lower()
        tokens = self._tokenize(text_lower)
        cleaned_tokens = [self._clean_word(t) for t in tokens]
        
        # Check for common negation patterns
        negation_window = 3  # Check within 3 words before or after
        
        for i, token in enumerate(cleaned_tokens):
            # Check if this token is potentially toxic word
            if token in ['bad', 'horrible', 'terrible', 'awful', 'hate', 'stupid', 'idiot', 
                        'dumb', 'ugly', 'disgusting', 'evil', 'worse', 'worst',
                        'pagal', 'bewakoof', 'chutiya', 'madarchod', 'bhenchod', 
                        'saala', 'harami', 'bekaar', 'bakwas', 'ganda', 'ghatiya']:
                # Look back for negation words within window
                start_idx = max(0, i - negation_window)
                preceding_tokens = cleaned_tokens[start_idx:i]
                
                # Look forward for negation words within window
                end_idx = min(len(cleaned_tokens), i + negation_window + 1)
                following_tokens = cleaned_tokens[i+1:end_idx]
                
                if any(neg_word in preceding_tokens for neg_word in self.negation_words) or \
                   any(neg_word in following_tokens for neg_word in self.negation_words):
                    return True
        
        return False

    def _predict_scores(self, text: str) -> Dict[str, float]:
        scores = self.model.predict(text)
        normalized = {}
        for label, value in scores.items():
            if isinstance(value, list):
                normalized[label] = float(value[0])
            else:
                normalized[label] = float(value)
        return normalized

    def toxicity_probability(self, score_map: Dict[str, float], text: str = "") -> float:
        base = 0.0
        for label, weight in self.severity_weights.items():
            if label in score_map:
                base += weight * score_map[label]
        
        # Apply calibration bias
        base = base + self.calibration_bias
        base = max(0.0, min(1.0, base))
        
        # Reduce score if negation is detected near toxic words
        if text and self._has_negation_near_toxic(text):
            # Significantly reduce the score when negation is detected
            base = base * 0.3  # Reduce to 30% of original score
            base = max(0.0, min(1.0, base))
        
        return base

    def severity_score(self, score_map: Dict[str, float], text: str = "") -> float:
        return round(self.toxicity_probability(score_map, text=text) * 100.0, 2)

    @staticmethod
    def _binary_label(labels: Dict[str, int]) -> int:
        return 1 if max(labels.values()) > 0 else 0

    def _calibrate_rows(self, rows: List[Tuple[str, Dict[str, int]]]) -> Dict[str, float]:
        y_true: List[int] = []
        y_pred: List[float] = []

        for comment, labels in rows:
            pred_scores = self._predict_scores(comment)
            y_pred.append(self.toxicity_probability(pred_scores, text=comment))
            y_true.append(self._binary_label(labels))

        if not y_true:
            raise ValueError("No labeled rows were found for calibration.")

        best_threshold = 0.5
        best_acc = -1.0
        for i in range(5, 96):
            threshold = i / 100.0
            acc = self._accuracy_from_threshold(y_true, y_pred, threshold)
            if acc > best_acc:
                best_acc = acc
                best_threshold = threshold

        avg_pred = sum(y_pred) / len(y_pred)
        avg_true = sum(y_true) / len(y_true)
        self.calibration_bias = avg_true - avg_pred
        self.calibrated_threshold = best_threshold
        return {
            "rows_used": len(y_true),
            "best_threshold": round(best_threshold, 4),
            "train_accuracy": round(best_acc, 4),
            "calibration_bias": round(self.calibration_bias, 4),
        }

    def _evaluate_rows(self, rows: List[Tuple[str, Dict[str, int]]]) -> Dict[str, float]:
        y_true: List[int] = []
        y_pred: List[float] = []

        for comment, labels in rows:
            scores = self._predict_scores(comment)
            y_pred.append(self.toxicity_probability(scores, text=comment))
            y_true.append(self._binary_label(labels))

        if not y_true:
            raise ValueError("No labeled rows were found for evaluation.")

        acc = self._accuracy_from_threshold(y_true, y_pred, self.calibrated_threshold)
        precision, recall, f1 = self._binary_metrics(y_true, y_pred, self.calibrated_threshold)
        return {
            "rows_used": len(y_true),
            "accuracy": round(acc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "threshold": round(self.calibrated_threshold, 4),
        }

    def calibrate_on_jigsaw_split(
        self,
        csv_path: str,
        test_ratio: float = 0.2,
        limit_rows: Optional[int] = 2000,
        seed: int = 42,
    ) -> Dict[str, object]:
        rows = self._load_jigsaw_rows(csv_path, require_labels=True, limit_rows=limit_rows)
        if not rows:
            raise ValueError(f"No rows available for train/test split from {csv_path}")

        random.Random(seed).shuffle(rows)
        split_index = max(1, int(len(rows) * (1.0 - test_ratio)))
        train_rows = rows[:split_index]
        test_rows = rows[split_index:]

        if not test_rows:
            raise ValueError("Test split is empty. Decrease split_ratio or increase data size.")

        train_stats = self._calibrate_rows(train_rows)
        test_stats = self._evaluate_rows(test_rows)
        train_severity_stats = self._evaluate_rows_severity(train_rows)
        test_severity_stats = self._evaluate_rows_severity(test_rows)

        return {
            "rows_total": len(rows),
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "split_ratio": test_ratio,
            "seed": seed,
            "train_stats": train_stats,
            "test_stats": test_stats,
            "train_severity_stats": train_severity_stats,
            "test_severity_stats": test_severity_stats,
        }

    def calibrate_on_jigsaw(self, train_csv_path: str, limit_rows: Optional[int] = 2000) -> Dict[str, float]:
        y_true: List[int] = []
        y_pred: List[float] = []
        samples = self._load_jigsaw_rows(train_csv_path, require_labels=True, limit_rows=limit_rows)

        for comment, labels in samples:
            pred_scores = self._predict_scores(comment)
            y_pred.append(self.toxicity_probability(pred_scores, text=comment))
            y_true.append(1 if max(labels.values()) > 0 else 0)

        if not y_true:
            raise ValueError("No labeled rows were found for calibration.")

        best_threshold = 0.5
        best_acc = -1.0
        for i in range(5, 96):
            threshold = i / 100.0
            acc = self._accuracy_from_threshold(y_true, y_pred, threshold)
            if acc > best_acc:
                best_acc = acc
                best_threshold = threshold

        avg_pred = sum(y_pred) / len(y_pred)
        avg_true = sum(y_true) / len(y_true)
        self.calibration_bias = avg_true - avg_pred
        self.calibrated_threshold = best_threshold
        return {
            "rows_used": len(y_true),
            "best_threshold": round(best_threshold, 4),
            "train_accuracy": round(best_acc, 4),
            "calibration_bias": round(self.calibration_bias, 4),
        }

    def evaluate_on_jigsaw(self, test_csv_path: str, limit_rows: Optional[int] = 2000) -> Dict[str, float]:
        samples = self._load_jigsaw_rows(test_csv_path, require_labels=True, limit_rows=limit_rows)
        y_true: List[int] = []
        y_pred: List[float] = []

        for comment, labels in samples:
            scores = self._predict_scores(comment)
            y_pred.append(self.toxicity_probability(scores, text=comment))
            y_true.append(1 if max(labels.values()) > 0 else 0)

        if not y_true:
            raise ValueError("No labeled rows were found for evaluation.")

        acc = self._accuracy_from_threshold(y_true, y_pred, self.calibrated_threshold)
        precision, recall, f1 = self._binary_metrics(y_true, y_pred, self.calibrated_threshold)
        return {
            "rows_used": len(y_true),
            "accuracy": round(acc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "threshold": round(self.calibrated_threshold, 4),
        }

    @staticmethod
    def _accuracy_from_threshold(y_true: List[int], y_pred: List[float], threshold: float) -> float:
        correct = 0
        for expected, pred in zip(y_true, y_pred):
            predicted = 1 if pred >= threshold else 0
            if predicted == expected:
                correct += 1
        return correct / len(y_true)

    @staticmethod
    def _binary_metrics(y_true: List[int], y_pred: List[float], threshold: float) -> Tuple[float, float, float]:
        tp = fp = fn = 0
        for expected, pred in zip(y_true, y_pred):
            predicted = 1 if pred >= threshold else 0
            if predicted == 1 and expected == 1:
                tp += 1
            elif predicted == 1 and expected == 0:
                fp += 1
            elif predicted == 0 and expected == 1:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return precision, recall, f1

    def severity_label(self, text: str) -> int:
        score_map = self._predict_scores(text)
        severity = self.severity_score(score_map, text=text)
        return 1 if severity >= 34.0 else 0

    @staticmethod
    def _binary_metrics_from_labels(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float]:
        tp = fp = fn = 0
        for expected, predicted in zip(y_true, y_pred):
            if predicted == 1 and expected == 1:
                tp += 1
            elif predicted == 1 and expected == 0:
                fp += 1
            elif predicted == 0 and expected == 1:
                fn += 1
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return precision, recall, f1

    def _evaluate_rows(self, rows: List[Tuple[str, Dict[str, int]]]) -> Dict[str, float]:
        y_true: List[int] = []
        y_pred: List[float] = []

        for comment, labels in rows:
            scores = self._predict_scores(comment)
            y_pred.append(self.toxicity_probability(scores, text=comment))
            y_true.append(self._binary_label(labels))

        if not y_true:
            raise ValueError("No labeled rows were found for evaluation.")

        acc = self._accuracy_from_threshold(y_true, y_pred, self.calibrated_threshold)
        precision, recall, f1 = self._binary_metrics(y_true, y_pred, self.calibrated_threshold)
        return {
            "rows_used": len(y_true),
            "accuracy": round(acc, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "threshold": round(self.calibrated_threshold, 4),
        }

    def _evaluate_rows_severity(self, rows: List[Tuple[str, Dict[str, int]]]) -> Dict[str, float]:
        y_true: List[int] = []
        y_pred: List[int] = []

        for comment, labels in rows:
            y_pred.append(self.severity_label(comment))
            y_true.append(self._binary_label(labels))

        if not y_true:
            raise ValueError("No labeled rows were found for severity evaluation.")

        correct = sum(1 for expected, predicted in zip(y_true, y_pred) if expected == predicted)
        precision, recall, f1 = self._binary_metrics_from_labels(y_true, y_pred)
        return {
            "rows_used": len(y_true),
            "accuracy": round(correct / len(y_true), 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    def highlight_most_toxic_word(self, text: str) -> Tuple[str, float]:
        tokens = self._tokenize(text)
        best_token = ""
        best_drop = -1.0
        base_score = self.toxicity_probability(self._predict_scores(text), text=text)

        for i, token in enumerate(tokens):
            cleaned = self._clean_word(token)
            if not cleaned:
                continue
            masked = tokens.copy()
            masked[i] = ""
            masked_text = " ".join(part for part in masked if part.strip())
            if not masked_text:
                continue
            masked_score = self.toxicity_probability(self._predict_scores(masked_text), text=masked_text)
            drop = base_score - masked_score
            if drop > best_drop:
                best_drop = drop
                best_token = token

        return best_token, round(max(0.0, best_drop), 4)

    def analyze_english_comment(self, text: str) -> Dict[str, object]:
        class_scores = self._normalize_scores(self._predict_scores(text))
        severity = self.severity_score(class_scores, text=text)
        toxicity_prob = self.toxicity_probability(class_scores, text=text)
        is_toxic = toxicity_prob >= self.calibrated_threshold
        toxic_word, toxic_word_impact = self.highlight_most_toxic_word(text)

        return {
            "input_text": text,
            "language_path": "english",
            "class_scores": class_scores,
            "toxicity_probability": round(toxicity_prob, 4),
            "severity_score_0_to_100": severity,
            "is_toxic": bool(is_toxic),
            "most_toxic_word": toxic_word,
            "word_toxicity_impact": toxic_word_impact,
        }

    def is_hinglish(self, text: str) -> bool:
        words = [self._clean_word(word) for word in text.split()]
        words = [word for word in words if word]
        if not words:
            return False
        hinglish_hits = sum(1 for word in words if word in HINGLISH_TO_ENGLISH)
        ratio = hinglish_hits / len(words)
        return ratio >= 0.2

    def _opus_translate_word(self, word: str) -> Optional[str]:
        url = "https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-hi-en"
        payload = json.dumps({"inputs": word}).encode("utf-8")
        req = request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with request.urlopen(req, timeout=4) as response:
                parsed = json.loads(response.read().decode("utf-8"))
                if isinstance(parsed, list) and parsed and "translation_text" in parsed[0]:
                    return str(parsed[0]["translation_text"]).strip().lower()
        except (error.URLError, error.HTTPError, TimeoutError, ValueError, json.JSONDecodeError):
            return None
        return None

    def translate_hinglish_word_by_word(self, text: str) -> Tuple[str, List[Dict[str, str]]]:
        tokens = self._tokenize(text)
        mapped_tokens: List[str] = []
        mappings: List[Dict[str, str]] = []

        for token in tokens:
            cleaned = self._clean_word(token)
            if not cleaned:
                mapped_tokens.append(token)
                continue

            translated = HINGLISH_TO_ENGLISH.get(cleaned)
            if translated is None:
                translated = self._opus_translate_word(cleaned)
            if not translated:
                translated = cleaned

            mapped_tokens.append(translated)
            mappings.append({"source_word": token, "english_word": translated})

        translated_text = " ".join(mapped_tokens)
        return translated_text, mappings

    def _most_toxic_mapped_word(self, mappings: List[Dict[str, str]]) -> Tuple[str, float]:
        best_word = ""
        best_score = -1.0
        for pair in mappings:
            english_word = pair["english_word"]
            if not english_word.strip():
                continue
            score_map = self._predict_scores(english_word)
            score = self.toxicity_probability(score_map, text=english_word)
            if score > best_score:
                best_score = score
                best_word = pair["source_word"]
        return best_word, round(max(0.0, best_score), 4)

    def analyze_comment(self, text: str) -> Dict[str, object]:
        if self.is_hinglish(text):
            translated_text, mappings = self.translate_hinglish_word_by_word(text)
            class_scores = self._normalize_scores(self._predict_scores(translated_text))
            tox_prob = self.toxicity_probability(class_scores, text=translated_text)
            most_toxic_original_word, word_tox = self._most_toxic_mapped_word(mappings)
            return {
                "input_text": text,
                "language_path": "hinglish_to_english",
                "translated_text": translated_text,
                "word_mappings": mappings,
                "class_scores": class_scores,
                "toxicity_probability": round(tox_prob, 4),
                "severity_score_0_to_100": self.severity_score(class_scores, text=translated_text),
                "is_toxic": bool(tox_prob >= self.calibrated_threshold),
                "most_toxic_word": most_toxic_original_word,
                "word_toxicity_impact": word_tox,
            }
        return self.analyze_english_comment(text)

    @staticmethod
    def _load_jigsaw_rows(
        csv_path: str, require_labels: bool = True, limit_rows: Optional[int] = None
    ) -> List[Tuple[str, Dict[str, int]]]:
        rows: List[Tuple[str, Dict[str, int]]] = []
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {csv_path}")

        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                comment = row.get("comment_text", "")
                if not comment:
                    continue
                labels: Dict[str, int] = {}
                if require_labels:
                    for label in JIGSAW_LABELS:
                        raw = row.get(label)
                        if raw is None or raw == "":
                            labels[label] = -1
                        else:
                            labels[label] = int(float(raw))
                    # Test CSV can include -1 placeholders in unlabeled rows.
                    if all(value == -1 for value in labels.values()):
                        continue
                rows.append((comment, labels))
                if limit_rows is not None and len(rows) >= limit_rows:
                    break
        return rows
