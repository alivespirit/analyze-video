import os
import hashlib
import logging
import time
import cv2
import numpy as np
from openvino import Core


logger = logging.getLogger()

# Cache gallery embeddings per path to avoid reloading within the same process
_GALLERY_CACHE: dict[str, list[np.ndarray]] = {}
_GALLERY_PATH_CACHE: dict[str, list[str]] = {}
_GALLERY_SIG_CACHE: dict[str, str] = {}
# Per-file "size|mtime_ns" aligned with _GALLERY_PATH_CACHE — lets a rebuild reuse embeddings
# of unchanged files and only embed new/changed ones (incremental rebuild).
_GALLERY_FILESIG_CACHE: dict[str, list[str]] = {}
_CACHE_DIR = os.environ.get("REID_CACHE_DIR", os.path.join(os.path.dirname(__file__), "temp"))


class PersonReID:
    """OpenVINO-based person re-identification helper.

    Loads `person-reidentification-retail-0288` and builds a reference gallery
    from images in a folder. Provides `identify()` to compare a person crop
    against the gallery using cosine similarity of normalized embeddings.
    """

    def __init__(self, model_path: str, gallery_path: str, threshold: float = 0.65, file_basename: str | None = None,
                 negative_gallery_path: str | None = None, negative_margin: float = 0.0):
        self.threshold = float(threshold)
        self.model_path = model_path
        self.gallery_vectors: list[np.ndarray] = []
        self.gallery_paths: list[str] = []
        self.negative_vectors: list[np.ndarray] = []
        self.negative_paths: list[str] = []
        self.file_basename = file_basename
        self.negative_margin = float(negative_margin or 0.0)

        def _lp():
            return f"[{self.file_basename}] " if self.file_basename else ""
        self._lp = _lp

        logger.debug("%sReID: Initializing model from %s", self._lp(), model_path)
        self.core = Core()
        self.model = self.core.read_model(model_path)
        self.compiled_model = self.core.compile_model(self.model, "CPU")
        self.output_layer = self.compiled_model.output(0)

        self.load_gallery(gallery_path)
        # Load optional negative gallery
        if negative_gallery_path:
            try:
                self.negative_vectors, self.negative_paths = self.load_gallery_vectors(negative_gallery_path, with_paths=True)
                logger.debug("%sReID: Loaded %d negative vector(s) from %s.", self._lp(), len(self.negative_vectors), negative_gallery_path)
            except Exception as e:
                logger.debug("%sReID: Failed to load negative gallery %s: %s", self._lp(), negative_gallery_path, e)

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        # Model expects 128x256 resolution, BGR input
        img = cv2.resize(img, (128, 256))
        # Change Layout from HWC to NCHW
        img = img.transpose((2, 0, 1))
        # Add batch dimension
        img = np.expand_dims(img, 0)
        return img.astype(np.float32)

    def get_embedding(self, img_crop: np.ndarray) -> np.ndarray:
        input_data = self.preprocess(img_crop)
        # Run inference
        result = self.compiled_model([input_data])[self.output_layer]
        # Normalize the vector (crucial for cosine similarity)
        vec = result[0]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def load_gallery(self, gallery_path: str) -> None:
        if not os.path.exists(gallery_path):
            logger.warning(f"{self._lp()}ReID: Gallery not found at {gallery_path}.")
            return
        # Delegate to the generic loader and assign to instance state
        vectors, paths = self.load_gallery_vectors(gallery_path, with_paths=True)
        self.gallery_vectors = vectors
        self.gallery_paths = paths
        logger.debug("%sReID: Loaded %d reference image(s) from %s.", self._lp(), len(vectors), gallery_path)

    def load_gallery_vectors(self, gallery_path: str, with_paths: bool = False) -> list[np.ndarray] | tuple[list[np.ndarray], list[str]]:
        """Loader returning embedding vectors list for a gallery path (used for negatives too)."""
        gallery_path = os.path.abspath(gallery_path)
        if not os.path.exists(gallery_path):
            return ([], []) if with_paths else []

        try:
            os.makedirs(_CACHE_DIR, exist_ok=True)
        except Exception:
            pass
        model_key = hashlib.sha1(os.path.abspath(self.model_path).encode("utf-8")).hexdigest()[:8]
        gallery_key = hashlib.sha1(os.path.abspath(gallery_path).encode("utf-8")).hexdigest()[:16]
        cache_npz = os.path.join(_CACHE_DIR, f"reid_gallery_cache_{gallery_key}_{model_key}.npz")

        files = sorted(f for f in os.listdir(gallery_path) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        current_count = len(files)
        latest_mtime = 0.0
        sig_hasher = hashlib.sha1()
        file_sigs: dict[str, str] = {}  # filename -> "size|mtime_ns"
        for f in files:
            try:
                path = os.path.join(gallery_path, f)
                st = os.stat(path)
                latest_mtime = max(latest_mtime, st.st_mtime)
                fsig = f"{int(st.st_size)}|{int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1_000_000_000)))}"
                file_sigs[f] = fsig
                # Same bytes as before ("name|size|mtime_ns\n"), so existing caches stay valid.
                sig_hasher.update(f.encode("utf-8", errors="ignore"))
                sig_hasher.update(b"|")
                sig_hasher.update(fsig.encode("ascii", errors="ignore"))
                sig_hasher.update(b"\n")
            except Exception:
                continue
        current_sig = sig_hasher.hexdigest()

        def _aligned_sigs(paths):
            # Valid only when the cache signature matches the current listing.
            return [file_sigs.get(os.path.basename(p), "") for p in paths]

        cached = _GALLERY_CACHE.get(gallery_path)
        cached_paths = _GALLERY_PATH_CACHE.get(gallery_path)
        cached_sig = _GALLERY_SIG_CACHE.get(gallery_path)
        rebuild_reason = "cache miss or stale cache"
        if cached is not None and cached_paths is not None and len(cached) == len(cached_paths) and cached_sig == current_sig:
            logger.debug("%sReID: Gallery cache hit (in-memory): %d vectors from %s.", self._lp(), len(cached), gallery_path)
            return (cached, cached_paths) if with_paths else cached

        # Embeddings we may reuse on rebuild: abs path -> (file_sig, vector).
        reuse: dict[str, tuple[str, np.ndarray]] = {}
        cached_fsigs = _GALLERY_FILESIG_CACHE.get(gallery_path)
        if cached is not None and cached_paths is not None and len(cached) == len(cached_paths) and cached_sig is not None and cached_sig != current_sig:
            rebuild_reason = "gallery changed since in-memory cache was built"
            if cached_fsigs is not None and len(cached_fsigs) == len(cached_paths):
                reuse = {p: (fs, v) for p, fs, v in zip(cached_paths, cached_fsigs, cached) if fs}

        if os.path.exists(cache_npz):
            try:
                npz_mtime = os.path.getmtime(cache_npz)
                with np.load(cache_npz, allow_pickle=False) as data:
                    vectors = data["vectors"] if "vectors" in data.files else None
                    paths_arr = data["paths"] if "paths" in data.files else None
                    saved_count = int(data["count"]) if "count" in data.files else (vectors.shape[0] if vectors is not None else 0)
                    saved_sig = str(data["signature"]) if "signature" in data.files else None
                    saved_fsigs = [str(x) for x in data["file_sigs"]] if "file_sigs" in data.files else None

                # Backward-compatible refresh logic:
                # - Prefer exact signature match for correctness.
                # - Fallback to old mtime/count check for legacy caches without signature.
                sig_ok = (saved_sig == current_sig) if saved_sig is not None else (npz_mtime >= latest_mtime and saved_count == current_count)
                if vectors is not None and paths_arr is not None and sig_ok and saved_count == current_count:
                    vectors_list = [vectors[i] for i in range(vectors.shape[0])]
                    paths_list = [str(paths_arr[i]) for i in range(paths_arr.shape[0])]
                    if len(vectors_list) == len(paths_list):
                        logger.debug("%sReID: Gallery cache hit (npz): %d vectors from %s.", self._lp(), len(vectors_list), cache_npz)
                        _GALLERY_CACHE[gallery_path] = vectors_list
                        _GALLERY_PATH_CACHE[gallery_path] = paths_list
                        _GALLERY_SIG_CACHE[gallery_path] = current_sig
                        _GALLERY_FILESIG_CACHE[gallery_path] = _aligned_sigs(paths_list)
                        return (vectors_list, paths_list) if with_paths else vectors_list
                # Stale npz: its per-file sigs (if saved) still let unchanged files be reused.
                if not reuse and vectors is not None and paths_arr is not None and saved_fsigs is not None \
                        and len(saved_fsigs) == vectors.shape[0] == paths_arr.shape[0]:
                    reuse = {str(paths_arr[i]): (saved_fsigs[i], vectors[i]) for i in range(vectors.shape[0]) if saved_fsigs[i]}
            except Exception:
                pass

        logger.info("%sReID: Building gallery embeddings from images in %s (%s).", self._lp(), gallery_path, rebuild_reason)

        t0 = time.monotonic()
        vectors_list: list[np.ndarray] = []
        paths_list: list[str] = []
        fsigs_list: list[str] = []
        reused = 0
        for filename in files:
            path = os.path.join(gallery_path, filename)
            fsig = file_sigs.get(filename, "")
            old = reuse.get(path)
            if old is not None and fsig and old[0] == fsig:
                vectors_list.append(old[1])
                paths_list.append(path)
                fsigs_list.append(fsig)
                reused += 1
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            try:
                vec = self.get_embedding(img)
                vectors_list.append(vec)
                paths_list.append(path)
                fsigs_list.append(fsig)
            except Exception:
                continue
        logger.info("%sReID: Gallery embeddings ready: %d reused, %d embedded in %.1fs.",
                    self._lp(), reused, len(vectors_list) - reused, time.monotonic() - t0)
        _GALLERY_CACHE[gallery_path] = vectors_list
        _GALLERY_PATH_CACHE[gallery_path] = paths_list
        _GALLERY_SIG_CACHE[gallery_path] = current_sig
        _GALLERY_FILESIG_CACHE[gallery_path] = fsigs_list
        if len(vectors_list) > 0:
            try:
                vectors_array = np.stack(vectors_list)
                np.savez(
                    cache_npz,
                    vectors=vectors_array,
                    paths=np.array(paths_list),
                    count=len(vectors_list),
                    signature=np.array(current_sig),
                    file_sigs=np.array(fsigs_list),
                )
            except Exception:
                pass
        return (vectors_list, paths_list) if with_paths else vectors_list

    def identify(self, person_crop: np.ndarray) -> tuple[bool, float]:
        """Return (is_match, max_score) against loaded gallery."""
        if len(self.gallery_vectors) == 0:
            return False, 0.0

        target_vec = self.get_embedding(person_crop)
        max_score = 0.0
        # Compare against every photo in gallery using cosine similarity
        for ref_vec in self.gallery_vectors:
            score = float(np.dot(target_vec, ref_vec))
            if score > max_score:
                max_score = score

        is_match = max_score >= self.threshold
        return is_match, max_score

    def identify_with_negatives(self, person_crop: np.ndarray) -> tuple[bool, float, float]:
        """Return (is_match, pos_score, neg_score) using margin vs negatives (if available)."""
        if len(self.gallery_vectors) == 0:
            return False, 0.0, 0.0

        target_vec = self.get_embedding(person_crop)
        pos_score = 0.0
        for ref_vec in self.gallery_vectors:
            s = float(np.dot(target_vec, ref_vec))
            if s > pos_score:
                pos_score = s
        neg_score = 0.0
        if len(self.negative_vectors) > 0:
            for neg_vec in self.negative_vectors:
                s = float(np.dot(target_vec, neg_vec))
                if s > neg_score:
                    neg_score = s
        is_match = (pos_score >= self.threshold) and ((pos_score - neg_score) >= self.negative_margin)
        return is_match, pos_score, neg_score
