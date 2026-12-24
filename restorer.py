import json
import math
import re
import unicodedata
from pathlib import Path


_DATA_DIR = Path(__file__).resolve().parent
_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]+|\s+", flags=re.UNICODE)


def remove_diacritics(text):
    """Return a lowercase lookup form with Vietnamese accents removed."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    unmarked = "".join(
        char for char in decomposed
        if unicodedata.category(char) != "Mn"
    )
    return unicodedata.normalize("NFC", unmarked)


def has_diacritics(word):
    return remove_diacritics(word).casefold() != word.casefold()


def apply_case(original, replacement):
    if original.isupper():
        return replacement.upper()
    if original.istitle():
        return replacement.capitalize()
    return replacement


class DiacriticRestorer:
    def __init__(
        self,
        accent_file=None,
        unigram_file=None,
        bigram_file=None,
        beam_size=8,
    ):
        self.accent_file = Path(accent_file or _DATA_DIR / "accent_map.json")
        self.unigram_file = Path(unigram_file or _DATA_DIR / "unigram.json")
        self.bigram_file = Path(bigram_file or _DATA_DIR / "bigram.json")
        self.beam_size = max(1, int(beam_size))

        self.accent_map = self._load_json(self.accent_file)
        self.unigram = self._load_json(self.unigram_file)
        self.bigram = self._load_json(self.bigram_file)
        self._validate_data()

        self._unigram_counts = {
            word.casefold(): count for word, count in self.unigram.items()
        }
        self._bigram_counts = {}
        self._bigram_totals = {}
        for pair, count in self.bigram.items():
            previous, current = pair.split("|", 1)
            previous = self._normalize_word(previous)
            current = self._normalize_word(current)
            self._bigram_counts[(previous, current)] = count
            self._bigram_totals[previous] = (
                self._bigram_totals.get(previous, 0) + count
            )
        self._unigram_total = sum(self._unigram_counts.values())

    @staticmethod
    def _load_json(path):
        try:
            with path.open(encoding="utf-8") as data_file:
                data = json.load(data_file)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Required data file not found: {path}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object.")
        return data

    @staticmethod
    def _normalize_word(word):
        if word == "<s>":
            return word
        return unicodedata.normalize("NFC", word).casefold()

    def _validate_data(self):
        for key, candidates in self.accent_map.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Accent map keys must be non-empty strings.")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(
                    f"Candidates for '{key}' must be a non-empty list."
                )
            if not all(
                isinstance(word, str) and word.strip()
                for word in candidates
            ):
                raise ValueError(f"Invalid candidate in '{key}'.")

        for word, count in self.unigram.items():
            if not isinstance(word, str) or not word.strip():
                raise ValueError("Unigram keys must be non-empty strings.")
            self._validate_count(count, f"Unigram '{word}'")

        for pair, count in self.bigram.items():
            if (
                not isinstance(pair, str)
                or pair.count("|") != 1
                or not all(part.strip() for part in pair.split("|"))
            ):
                raise ValueError(
                    "Bigram keys must have the form 'previous|current'."
                )
            self._validate_count(count, f"Bigram '{pair}'")

    @staticmethod
    def _validate_count(count, label):
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float))
            or not math.isfinite(count)
            or count < 0
        ):
            raise ValueError(f"{label} must be a finite non-negative number.")

    def get_candidates(self, word):
        if has_diacritics(word):
            return [word]

        key = remove_diacritics(word).casefold()
        candidates = self.accent_map.get(key)
        if not candidates:
            return [word]

        unique_candidates = list(dict.fromkeys(candidates))
        return [apply_case(word, candidate) for candidate in unique_candidates]

    def score(self, previous, current):
        previous = self._normalize_word(previous)
        current = self._normalize_word(current)
        bigram_count = self._bigram_counts.get((previous, current), 0)

        if bigram_count > 0:
            vocabulary_size = max(1, len(self._unigram_counts))
            probability = (bigram_count + 1) / (
                self._bigram_totals[previous] + vocabulary_size
            )
            return math.log(probability)

        unigram_count = self._unigram_counts.get(current, 0)
        if unigram_count > 0 and self._unigram_total > 0:
            probability = (unigram_count + 1) / (
                self._unigram_total + len(self._unigram_counts)
            )
            return math.log(probability)
        return -15.0

    @staticmethod
    def tokenize(text):
        return _TOKEN_PATTERN.findall(text)

    def restore(self, text, beam_size=None, previous_context=None):
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")
        if not text:
            return {
                "text": text,
                "status": "PASS",
                "unknown_words": [],
                "uncertain_words": [],
                "score": 0.0,
            }

        size = max(
            1,
            int(self.beam_size if beam_size is None else beam_size),
        )
        previous_word = "<s>"
        if previous_context:
            context = previous_context.rstrip()
            if context and not re.search(r"[.!?;:]$", context):
                for context_token in reversed(self.tokenize(context)):
                    if context_token.isalpha():
                        previous_word = context_token
                        break
                    if re.search(r"[.!?;:]", context_token):
                        break

        beams = [(0.0, [], previous_word, [])]
        unknown_words = []

        for token in self.tokenize(text):
            if token.isspace():
                beams = [
                    (score, output + [token], previous, uncertain)
                    for score, output, previous, uncertain in beams
                ]
                continue

            if not token.isalpha():
                resets_context = bool(re.search(r"[.!?;:]", token))
                beams = [
                    (
                        score,
                        output + [token],
                        "<s>" if resets_context else previous,
                        uncertain,
                    )
                    for score, output, previous, uncertain in beams
                ]
                continue

            candidates = self.get_candidates(token)
            key = remove_diacritics(token).casefold()
            if key not in self.accent_map and not has_diacritics(token):
                unknown_words.append(token)

            new_beams = []
            for score, output, previous, uncertain in beams:
                for candidate in candidates:
                    new_uncertain = uncertain
                    if len(candidates) > 1:
                        new_uncertain = uncertain + [token]
                    new_beams.append((
                        score + self.score(previous, candidate),
                        output + [candidate],
                        candidate,
                        new_uncertain,
                    ))

            new_beams.sort(key=lambda beam: beam[0], reverse=True)
            unique_beams = []
            seen_outputs = set()
            for beam in new_beams:
                signature = tuple(beam[1])
                if signature in seen_outputs:
                    continue
                seen_outputs.add(signature)
                unique_beams.append(beam)
                if len(unique_beams) >= size:
                    break
            beams = unique_beams

        best_score, best_output, _, uncertain = beams[0]
        unknown_words = list(dict.fromkeys(unknown_words))
        uncertain = list(dict.fromkeys(uncertain))
        return {
            "text": "".join(best_output),
            "status": "WARNING" if unknown_words or uncertain else "PASS",
            "unknown_words": unknown_words,
            "uncertain_words": uncertain,
            "score": round(best_score, 4),
        }

    def restore_simple(self, text):
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        output = []
        for token in self.tokenize(text):
            if not token.isalpha():
                output.append(token)
                continue
            candidates = self.get_candidates(token)
            output.append(max(
                candidates,
                key=lambda word: self._unigram_counts.get(
                    self._normalize_word(word), 0
                ),
            ))
        return "".join(output)


if __name__ == "__main__":
    restorer = DiacriticRestorer()
    while True:
        text = input("\nNhập câu (exit để thoát): ")
        if text.casefold() == "exit":
            break
        result = restorer.restore(text)
        print("Kết quả:", result["text"])
        print("Trạng thái:", result["status"])
        print("Từ chưa nhận diện:", result["unknown_words"])
        print("Từ cần kiểm tra:", result["uncertain_words"])
        print("Điểm:", result["score"])
