"""
extract.py — Crop, pHash dedupe, cache, and VLM extraction

Responsibilities:
  1. Crop a frame to its detected bounding box (+ padding).
  2. Downscale to a token-efficient width (~300–500 px).
  3. Compute a perceptual hash (pHash) for cheap deduplication.
  4. Maintain an on-disk hash→JSON cache so identical scoreboard states
     are never re-sent to the VLM.
  5. Batch unique crops into multi-image Gemini API calls.
  6. Parse and return structured JSON from the VLM response.

Environment variables:
    GOOGLE_API_KEY      — required for VLM calls (free at aistudio.google.com)
    CACHE_DIR           — directory for the hash cache (default: ./cache)
    VLM_MODEL           — Gemini model ID (default: gemini-2.5-flash)
    VLM_BATCH_SIZE      — max images per API call (default: 5)
    CROP_TARGET_WIDTH   — resize width in px (default: 400)
    CROP_PADDING        — bbox padding in px (default: 10)
    PHASH_THRESHOLD     — max hamming distance to consider "same" (default: 8)
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (env-overridable)
# ---------------------------------------------------------------------------

CACHE_DIR = Path(os.environ.get("CACHE_DIR", "cache"))
VLM_MODEL = os.environ.get("VLM_MODEL", "gemini-3.6-flash")
VLM_BATCH_SIZE = int(os.environ.get("VLM_BATCH_SIZE", "5"))
CROP_TARGET_WIDTH = int(os.environ.get("CROP_TARGET_WIDTH", "900"))  # wider for bowling tables
CROP_PADDING = int(os.environ.get("CROP_PADDING", "20"))
PHASH_THRESHOLD = int(os.environ.get("PHASH_THRESHOLD", "8"))
SAVE_CROPS = os.environ.get("SAVE_CROPS", "1") == "1"  # save crops to disk for debugging

# Prompt sent to Gemini for every batch of scoreboard crops.
EXTRACTION_PROMPT = (
    "You are a sports data extraction assistant. You will receive one or more "
    "scoreboard images from a sports broadcast video.\n\n"

    "IMPORTANT: Look very carefully at the ENTIRE image. Read every row, every "
    "column, and every number visible.\n\n"

    "For a BOWLING scoreboard you will see:\n"
    "- A table with player name/initial in the leftmost column (e.g. J, V, P, T)\n"
    "- Columns numbered 1 through 10 for each frame\n"
    "- In each frame cell: the roll results on top (X=strike, /=spare, -=miss, "
    "digit=pins knocked down)\n"
    "- Below the roll results: a smaller cumulative running score number\n"
    "- A TTL or total column on the far right showing each player's current total\n"
    "- One row may be highlighted (yellow/bright) — that is the active player\n\n"

    "Extract ALL players you see. For each player read:\n"
    "  - name: the letter/name in the leftmost column\n"
    "  - frames: array of frame objects, each with 'rolls' (list of roll symbols) "
    "and 'cumulative' (the running total shown below, null if not yet shown)\n"
    "  - total: the TTL column number at the far right (null if 0 or not shown)\n"
    "  - is_active: true if this row is highlighted/yellow\n\n"

    "Return ONLY a JSON array with no markdown, no code fences, no explanation.\n"
    "Each element of the array corresponds to one image sent.\n\n"

    "For BOWLING use this exact structure:\n"
    "[{\"sport\":\"bowling\","
    "\"home_team\":null,\"away_team\":null,"
    "\"home_score\":null,\"away_score\":null,"
    "\"period\":null,\"game_clock\":null,"
    "\"players\":["
    "{\"name\":\"J\","
    "\"frames\":["
    "{\"rolls\":[\"X\"],\"cumulative\":15},"
    "{\"rolls\":[\"5\",\"-\"],\"cumulative\":20},"
    "{\"rolls\":[\"-\",\"7\"],\"cumulative\":27},"
    "{\"rolls\":[\"4\",\"-\"],\"cumulative\":31},"
    "{\"rolls\":[\"X\"],\"cumulative\":null}"
    "],\"total\":41,\"is_active\":false},"
    "{\"name\":\"V\","
    "\"frames\":["
    "{\"rolls\":[\"8\",\"-\"],\"cumulative\":8},"
    "{\"rolls\":[\"3\",\"-\"],\"cumulative\":11},"
    "{\"rolls\":[\"-\",\"7\"],\"cumulative\":19},"
    "{\"rolls\":[\"1\",\"8\"],\"cumulative\":28},"
    "{\"rolls\":[\"1\",\"9\"],\"cumulative\":null}"
    "],\"total\":37,\"is_active\":true},"
    "{\"name\":\"P\","
    "\"frames\":["
    "{\"rolls\":[\"X\"],\"cumulative\":20},"
    "{\"rolls\":[\"4\",\"/\"],\"cumulative\":39},"
    "{\"rolls\":[\"-\",\"6\"],\"cumulative\":48},"
    "{\"rolls\":[\"6\",\"-\"],\"cumulative\":54}"
    "],\"total\":54,\"is_active\":false},"
    "{\"name\":\"T\","
    "\"frames\":["
    "{\"rolls\":[\"6\",\"1\"],\"cumulative\":7},"
    "{\"rolls\":[\"1\",\"/\"],\"cumulative\":25},"
    "{\"rolls\":[\"8\",\"-\"],\"cumulative\":33},"
    "{\"rolls\":[\"3\",\"4\"],\"cumulative\":40}"
    "],\"total\":40,\"is_active\":false}"
    "],\"extra\":{}}]\n\n"

    "For TEAM SPORTS (basketball, football, soccer etc):\n"
    "[{\"sport\":\"basketball\","
    "\"home_team\":\"LAL\",\"away_team\":\"GSW\","
    "\"home_score\":88,\"away_score\":92,"
    "\"period\":\"Q3\",\"game_clock\":\"4:32\","
    "\"players\":null,\"extra\":{}}]"
)


# ---------------------------------------------------------------------------
# Perceptual hash utilities
# ---------------------------------------------------------------------------

def phash(image: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """
    Compute a difference perceptual hash (dHash) of an image.

    Returns a flat boolean numpy array of length ``hash_size * hash_size``.
    The image is converted to greyscale, resized, and horizontal gradient
    bits are compared to produce a compact fingerprint.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Resize to (hash_size+1) × hash_size so we can compare adjacent pixels
    resized = cv2.resize(grey, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]   # shape: (hash_size, hash_size)
    return diff.flatten()


def hamming_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Hamming distance between two boolean hash arrays."""
    return int(np.count_nonzero(a != b))


def hash_to_hex(h: np.ndarray) -> str:
    """Pack a boolean hash array into a compact hex string for use as a cache key."""
    packed = np.packbits(h)
    return packed.tobytes().hex()


# ---------------------------------------------------------------------------
# Crop utilities
# ---------------------------------------------------------------------------

def crop_and_resize(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding: int = CROP_PADDING,
    target_width: int = CROP_TARGET_WIDTH,
) -> np.ndarray:
    """
    Crop ``frame`` to ``bbox`` with ``padding`` on each side, then resize to
    ``target_width`` pixels wide (aspect-ratio preserved).

    Parameters
    ----------
    frame   : BGR image as a numpy array.
    bbox    : (x1, y1, x2, y2) in pixel coordinates.
    padding : Extra pixels added to each edge before clamping to image bounds.
    target_width : Output width in pixels.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # Apply padding, clamped to frame boundaries
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    crop = frame[y1:y2, x1:x2]

    # Downscale width; keep aspect ratio
    crop_h, crop_w = crop.shape[:2]
    if crop_w > target_width:
        scale = target_width / crop_w
        new_w = target_width
        new_h = max(1, int(crop_h * scale))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return crop


def encode_image_b64(image: np.ndarray) -> str:
    """Encode a BGR numpy image as a base64 JPEG string for the API payload."""
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise RuntimeError("Failed to JPEG-encode image crop.")
    return base64.standard_b64encode(buffer).decode("utf-8")


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

class HashCache:
    """
    Persistent hash→JSON cache stored as individual JSON files under
    ``cache_dir``.  Keys are the hex pHash strings.
    """

    def __init__(self, cache_dir: Path = CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # In-memory mirror for fast look-ups within a single run
        self._memory: dict[str, dict[str, Any]] = {}
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        for path in self.cache_dir.glob("*.json"):
            try:
                with path.open() as f:
                    entry = json.load(f)
                self._memory[path.stem] = entry
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Skipping corrupt cache file %s: %s", path, exc)

    def get(self, hex_key: str) -> Optional[dict[str, Any]]:
        return self._memory.get(hex_key)

    def set(self, hex_key: str, data: dict[str, Any]) -> None:
        self._memory[hex_key] = data
        path = self.cache_dir / f"{hex_key}.json"
        try:
            with path.open("w") as f:
                json.dump(data, f, indent=2)
        except OSError as exc:
            logger.warning("Could not write cache entry %s: %s", hex_key, exc)

    def find_near(
        self,
        query_hash: np.ndarray,
        threshold: int = PHASH_THRESHOLD,
    ) -> Optional[tuple[str, dict[str, Any]]]:
        """
        Return the first cached entry whose pHash is within ``threshold``
        Hamming distance of ``query_hash``, or ``None`` if no match.
        """
        for hex_key, data in self._memory.items():
            stored_hash_bytes = bytes.fromhex(hex_key)
            stored_hash = np.unpackbits(np.frombuffer(stored_hash_bytes, dtype=np.uint8)).astype(bool)
            if hamming_distance(query_hash, stored_hash) <= threshold:
                return hex_key, data
        return None


# ---------------------------------------------------------------------------
# VLM extraction
# ---------------------------------------------------------------------------

class VLMExtractor:
    """
    Sends batches of scoreboard crop images to Google Gemini and returns
    structured JSON.

    Parameters
    ----------
    api_key    : Google AI Studio API key (falls back to $GOOGLE_API_KEY).
    model      : Gemini model ID (default: gemini-1.5-flash).
    batch_size : Maximum number of images per API request.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = VLM_MODEL,
        batch_size: int = VLM_BATCH_SIZE,
    ) -> None:
        try:
            import google.generativeai as genai  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "google-generativeai package not installed. "
                "Run: pip install google-generativeai"
            ) from exc

        resolved_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No Google API key provided. Pass api_key= or set $GOOGLE_API_KEY."
            )
        genai.configure(api_key=resolved_key)
        self._genai = genai
        self._model = genai.GenerativeModel(model)
        self.model = model
        self.batch_size = batch_size

    def extract_batch(
        self, crops: list[np.ndarray], full_frames: Optional[list[np.ndarray]] = None
    ) -> list[dict[str, Any]]:
        """
        Send up to ``batch_size`` crops (+ optional full frames) per API call.
        """
        results: list[dict[str, Any]] = []
        ff = full_frames or [None] * len(crops)

        for start in range(0, len(crops), self.batch_size):
            batch_crops  = crops[start : start + self.batch_size]
            batch_frames = ff[start : start + self.batch_size]
            results.extend(self._call_api(batch_crops, batch_frames))

        return results

    def _call_api(self, crops: list[np.ndarray], full_frames: list[Optional[np.ndarray]] = None) -> list[dict[str, Any]]:
        """Build multi-image message: full frame + crop side-by-side, then prompt."""
        import re
        import time as _time
        from PIL import Image as PILImage

        content: list[Any] = []

        for i, (crop, full) in enumerate(zip(crops, full_frames or [None]*len(crops))):
            content.append(f"Scoreboard image {i + 1}:")
            # Send full frame first (more context), then the tight crop
            if full is not None:
                rgb_full = cv2.cvtColor(full, cv2.COLOR_BGR2RGB)
                content.append(PILImage.fromarray(rgb_full))
                content.append("(cropped region:)")
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            content.append(PILImage.fromarray(rgb_crop))

        content.append(EXTRACTION_PROMPT)

        logger.debug("Sending %d image(s) to %s", len(crops), self.model)

        max_retries = 4
        for attempt in range(max_retries):
            try:
                response = self._model.generate_content(content)
                raw_text = response.text.strip()
                return self._parse_response(raw_text, expected_count=len(crops))

            except Exception as exc:  # noqa: BLE001
                exc_str = str(exc)

                # Parse retry_delay from the 429 message if present
                retry_after = None
                if "429" in exc_str or "quota" in exc_str.lower():
                    match = re.search(r"retry[_ ]in\s+([\d.]+)s", exc_str, re.IGNORECASE)
                    if not match:
                        match = re.search(r'"seconds":\s*(\d+)', exc_str)
                    if match:
                        retry_after = float(match.group(1)) + 2  # small buffer

                if retry_after is not None and attempt < max_retries - 1:
                    logger.warning(
                        "Rate limited (429) — waiting %.0fs before retry %d/%d…",
                        retry_after, attempt + 1, max_retries - 1,
                    )
                    _time.sleep(retry_after)
                    continue

                # Non-retryable or out of retries
                logger.error("Gemini API call failed: %s", exc)
                return [{"error": exc_str}] * len(crops)

    @staticmethod
    def _parse_response(
        raw: str, expected_count: int
    ) -> list[dict[str, Any]]:
        """
        Attempt to extract a JSON array from the raw VLM response.
        Falls back gracefully if parsing fails.
        """
        # Strip markdown code fences if present
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(
                line for line in lines if not line.startswith("```")
            ).strip()

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                while len(parsed) < expected_count:
                    parsed.append({"error": "missing entry in VLM response"})
                return parsed[:expected_count]
            if isinstance(parsed, dict):
                return [parsed] + [{"error": "missing entry"}] * (expected_count - 1)
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse failed: %s\nRaw response:\n%s", exc, raw)

        return [{"error": "unparseable VLM response", "raw": raw}] * expected_count


# ---------------------------------------------------------------------------
# High-level extractor (combines crop + dedupe + cache + VLM)
# ---------------------------------------------------------------------------

class ScoreboardExtractor:
    """
    Orchestrates cropping, deduplication, caching, and VLM extraction.

    Typical usage:
        extractor = ScoreboardExtractor()
        result = extractor.process(frame, bbox, timestamp=1.5)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Path = CACHE_DIR,
        model: str = VLM_MODEL,
        batch_size: int = VLM_BATCH_SIZE,
        target_width: int = CROP_TARGET_WIDTH,
        padding: int = CROP_PADDING,
        phash_threshold: int = PHASH_THRESHOLD,
    ) -> None:
        self.target_width = target_width
        self.padding = padding
        self.phash_threshold = phash_threshold
        self.cache = HashCache(cache_dir)
        self._vlm = VLMExtractor(api_key=api_key, model=model, batch_size=batch_size)

        # Buffer for pending (crop, full_frame, hash, timestamp) tuples awaiting VLM
        self._pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        # Last processed hash for sequential-duplicate skipping
        self._last_hash: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Single-frame path (returns immediately from cache or queues for VLM)
    # ------------------------------------------------------------------

    def process(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        timestamp: float = 0.0,
    ) -> Optional[dict[str, Any]]:
        """
        Process one frame.

        Returns a result dict immediately if the state is cached, otherwise
        queues it for the next :meth:`flush` call and returns ``None``.
        """
        crop = crop_and_resize(frame, bbox, self.padding, self.target_width)

        # Save crop to disk for debugging (set SAVE_CROPS=0 to disable)
        if SAVE_CROPS:
            debug_dir = CACHE_DIR / "debug_crops"
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_path = debug_dir / f"crop_t{timestamp:.1f}.jpg"
            cv2.imwrite(str(debug_path), crop)
            logger.info("Saved crop → %s  (size: %dx%d)", debug_path, crop.shape[1], crop.shape[0])

        h = phash(crop)
        hex_key = hash_to_hex(h)

        # 1. Skip if identical to the previous frame (sequential dedupe)
        if self._last_hash is not None and hamming_distance(h, self._last_hash) <= self.phash_threshold:
            logger.debug("ts=%.2f  sequential duplicate — skipped", timestamp)
            return None

        self._last_hash = h

        # 2. Cache hit (near-duplicate across the whole video)
        cached = self.cache.find_near(h, self.phash_threshold)
        if cached is not None:
            _, data = cached
            logger.debug("ts=%.2f  cache hit", timestamp)
            return {**data, "timestamp": timestamp, "source": "cache"}

        # 3. Queue for VLM — store both crop and full frame
        # Resize full frame to max 1280px wide so it doesn't bloat the API call
        full = frame.copy()
        fh, fw = full.shape[:2]
        if fw > 1280:
            scale = 1280 / fw
            full = cv2.resize(full, (1280, int(fh * scale)), interpolation=cv2.INTER_AREA)

        self._pending.append((crop, full, h, timestamp))
        logger.debug("ts=%.2f  queued for VLM (pending=%d)", timestamp, len(self._pending))
        return None

    def flush(self) -> list[dict[str, Any]]:
        """
        Send all queued crops to the VLM in batches.

        Returns a list of result dicts with timestamps attached.
        Call this after processing all frames (or periodically during a long
        video) to drain the queue and get VLM results.
        """
        if not self._pending:
            return []

        crops      = [item[0] for item in self._pending]
        full_frames= [item[1] for item in self._pending]
        hashes     = [item[2] for item in self._pending]
        timestamps = [item[3] for item in self._pending]

        logger.info("Flushing %d unique crops to VLM (%s)…", len(crops), self._vlm.model)
        vlm_results = self._vlm.extract_batch(crops, full_frames=full_frames)

        output: list[dict[str, Any]] = []
        for result, h, ts in zip(vlm_results, hashes, timestamps):
            hex_key = hash_to_hex(h)
            if "error" not in result:
                self.cache.set(hex_key, result)
            enriched = {**result, "timestamp": ts, "source": "vlm"}
            output.append(enriched)

        self._pending.clear()
        return output
