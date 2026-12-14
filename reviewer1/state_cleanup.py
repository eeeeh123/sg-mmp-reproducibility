"""Reclaim only Reviewer 1 scratch tensors after their consumers are durable."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tempfile

import checks
from checks import NEW, QUANTIZED_MCQ, STRUCT, p, read
from evidence import require
from experiments.revision_full.lifecycle import sha256

BANK = "precision_bank"
SCREEN = "screen_gptq_w4_split"
PENDING = "verified_pending_unlink"
DELETED = "reconstructible_state_deleted"


def guarded(path):
    """Reject links, junctions and aliases to externally managed state directories."""
    root = checks.OUT
    require(path.is_relative_to(root) and path.resolve() == path.absolute(),
            f"Unsafe Reviewer 1 path: {path}")
    require(not path.is_relative_to(p.STATE_DIR.resolve()), f"Protected v4 store: {path}")
    if path.exists():
        require(path.is_file() and path.stat().st_nlink == 1, f"Expected a private regular file: {path}")
    return path


def local_files(key, seed, variant):
    require(key in p.MODEL_SPECS and seed in p.CALIB_SEEDS, "Unknown model or calibration seed")
    allowed = NEW + QUANTIZED_MCQ + (BANK, SCREEN + str(p.CALIB_SEEDS.index(seed)))
    if seed != 41:
        allowed += STRUCT
    require(variant in allowed, f"Not a Reviewer 1 state: {variant}/c{seed}")
    folder = checks.OUT / "states" / key / str(seed)
    return guarded(folder / (variant + ".pt")), guarded(folder / (variant + ".json"))


def receipt_path(key, seed, variant):
    return guarded(checks.OUT / "lifecycle_receipts" / key / str(seed) / (variant + ".json"))


@contextmanager
def model_lock(key):
    """Serialize writers and manual cleanup for a model. OS locks die with the process."""
    path = guarded(checks.OUT / "locks" / f"{key}.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"Cannot acquire exclusive Reviewer 1 lock: {path}") from exc
        yield


def _sync_dir(folder):
    if os.name == "posix":
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    _sync_dir(path.parent)


def register_local_state(key, seed, variant):
    """Bind newly built scratch metadata to the bytes before the first evaluation."""
    state, metadata = local_files(key, seed, variant)
    if not state.exists():
        return  # Borrowed v4 tensors and their metadata are read-only.
    data = read(metadata)
    require(data["bytes"] == state.stat().st_size, f"Wrong state size: {state}")
    if "reviewer1_sha256" not in data:
        data["reviewer1_sha256"] = _record(state)["sha256"]
        data["reviewer1_mtime_ns"] = state.stat().st_mtime_ns
        _write_atomic(metadata, data)
    elif data.get("reviewer1_mtime_ns") != state.stat().st_mtime_ns:
        require(data["reviewer1_sha256"] == sha256(state), f"State changed before reuse: {state}")


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _record(path):
    if path.is_relative_to(checks.OUT):
        guarded(path)
    before = _signature(path)
    digest = sha256(path)
    require(before == _signature(path), f"File changed during validation: {path}")
    name = path.relative_to(p.ROOT) if path.is_relative_to(p.ROOT) else path
    return dict(path=name.as_posix(), bytes=before[2], sha256=digest)


def check_metadata(ev, seed, variant, meta):
    sel = ev.selection
    modules = sel["module_rows"]
    expected = dict(protocol_version=p.PROTOCOL_VERSION, model_key=ev.key,
                    calibration_seed=seed, variant=variant, model_snapshot=sel["model_snapshot"],
                    dataset_snapshot=sel["dataset_snapshot"])
    if variant == BANK or variant.startswith(SCREEN):
        expected.update(group_size=p.GROUP_SIZE, calibration_samples=p.CALIB_SAMPLES,
                        calibration_length=p.CALIB_LENGTH)
        if variant == BANK:
            expected.update(precision_entries=[4, 5, 6, 8], modules=len(modules),
                            calibration_dataset="wikitext train",
                            hessian_activation_tokens_per_module=p.CALIB_HESSIAN_TOKENS)
        else:
            i = p.CALIB_SEEDS.index(seed)
            expected.update(split_id=i, screen_seed=ev.splits[i]["seed"], quantizer="GPTQ-W4",
                            screened_layers=ev.layers, state_entries=len(modules))
    else:
        if variant in NEW:
            names = checks.allocation(ev.key, variant, sel, root=ev.root)
            expected.update(selection_sha256=p.json_sha256(sel), selected_module_names=sorted(names))
        elif variant in STRUCT:
            names = set(meta["selected_module_names"])
            require(names <= {x["name"] for x in modules}
                    and meta["selected_module_names"] == sorted(names)
                    and meta["allocation_details"]["selected_module_names"] == sorted(names),
                    f"Invalid structured allocation: {variant}")
            expected.update(state_entries=len(modules))
        else:
            names = set(sel["w8_module_names"]) if variant == "sg_mmp" else set()
            expected.update(state_entries=len(modules), selected_module_names=None)
            if variant == "sg_mmp":
                expected.update(selected_layers=sorted(sel["selected_layers"]))
        bits = p.average_bits(modules, names)
        target = 4 if variant == "gptq_w4" else sel["actual_avg_bits"]
        require(math.isclose(meta["parameter_weighted_average_bits"], bits, abs_tol=1e-6)
                and abs(bits - target) <= (0.01 if variant in STRUCT else 1e-6),
                f"Budget mismatch: {variant}")
    require(type(meta.get("bytes")) is int and meta["bytes"] > 0
            and all(k in meta and meta[k] == v for k, v in expected.items()),
            f"State metadata mismatch: {ev.key}/{variant}/c{seed}")


class Cleanup:
    """Only inspect known local .pt names. No globbing or arbitrary deletion targets."""

    def __init__(self, evidence, *, dry_run=False):
        self.ev = evidence
        self.key = evidence.key
        self.dry_run = dry_run
        self.reclaimed = 0
        self.previewed = set()

    def _release(self, seed, variant, paths):
        state, metadata = local_files(self.key, seed, variant)
        destination = receipt_path(self.key, seed, variant)
        if not state.exists() and not destination.exists():
            # Frozen, external, or never materialized. A local tensor must have a receipt.
            require(not metadata.exists(), f"Missing state and cleanup receipt for {metadata}")
            return
        meta = read(metadata)
        check_metadata(self.ev, seed, variant, meta)
        record = dict(protocol_version=p.PROTOCOL_VERSION, model_key=self.key, calibration_seed=seed,
                      variant=variant, metadata=_record(metadata), evidence=[_record(x) for x in paths])
        previous = read(destination) if destination.exists() else None
        if previous is not None:
            require(previous["action"] in (PENDING, DELETED) and
                    all(previous.get(k) == v for k, v in record.items())
                    and previous["state"]["bytes"] == meta["bytes"]
                    and previous["state"]["sha256"] == meta.get("reviewer1_sha256")
                    and len(previous["state"]["sha256"]) == 64,
                    f"Evidence differs from the cleanup receipt: {destination}")
            if previous["action"] == DELETED:
                require(not state.exists() and previous["bytes_deleted"] == meta["bytes"],
                        f"State or size differs from cleanup receipt: {state}")
                return
        if state.exists():
            stamp = _signature(state)
            require(stamp[2] == meta["bytes"], f"State size mismatch: {state}")
            tensor = _record(state)
            require(tensor["sha256"] == meta.get("reviewer1_sha256"),
                    f"Missing build digest or changed state. Preserved {state}")
            if self.dry_run:
                if state not in self.previewed:
                    print(f"[cleanup] would release {state} ({meta['bytes']} bytes)")
                    self.reclaimed += meta["bytes"]
                    self.previewed.add(state)
                return
            if previous is not None:
                require(tensor == previous["state"], f"Pending state was replaced: {state}")
            else:
                # A failed receipt write or a full disk must never leave an unaudited deletion.
                previous = dict(record, state=tensor, action=PENDING,
                                verified_at=datetime.now(timezone.utc).isoformat())
                _write_atomic(destination, previous)
            require(_signature(guarded(state)) == stamp and _record(metadata) == record["metadata"]
                    and [_record(x) for x in paths] == record["evidence"],
                    f"Files changed before cleanup: {state}")
            state.unlink()
            _sync_dir(state.parent)
            self.reclaimed += meta["bytes"]
        # A crash between unlink and finalization leaves a recoverable pending receipt.
        require(previous is not None and previous["action"] == PENDING, f"Missing pending receipt: {state}")
        if self.dry_run:
            print(f"[cleanup] would finalize pending receipt {destination}")
            return
        _write_atomic(destination, dict(previous, action=DELETED, bytes_deleted=meta["bytes"],
                                         deleted_at=datetime.now(timezone.utc).isoformat()))
        print(f"[cleanup] verified {variant}/c{seed}, released {meta['bytes']} bytes, receipt {destination}",
              flush=True)

    def screen(self, i):
        seed = p.CALIB_SEEDS[i]
        if len(self.ev.split_rows(i)) != len(self.ev.layers)+1:
            return False
        self._release(seed, SCREEN+str(i), [self.ev.screens/"splits.json", self.ev.screens/f"split_{i}.jsonl"])
        return True

    def variant(self, seed, name):
        paths = self.ev.consumers(name, seed)
        if paths is None:
            return False
        self._release(seed, name, paths)
        return True

    def bank(self, seed, *, require_complete=False):
        """Check all consumers again, including archived matches and external states."""
        bank, _ = local_files(self.key, seed, BANK)
        if not (require_complete or bank.exists() or receipt_path(self.key, seed, BANK).exists()):
            return False
        paths = []
        for name in NEW + STRUCT + QUANTIZED_MCQ:
            inputs = self.ev.consumers(name, seed)
            if inputs is None:
                require(not require_complete, f"Incomplete {self.key}/{name}/c{seed}")
                return False
            paths.extend(inputs)
            if name in STRUCT and seed == 41:
                continue  # Both original structural controls belong to v4.
            tensor, metadata = local_files(self.key, seed, name)
            receipt = receipt_path(self.key, seed, name)
            if tensor.exists() and not self.dry_run:
                require(not require_complete, f"Consumer state not yet cleaned: {tensor}")
                return False
            if metadata.exists() or receipt.exists() or tensor.exists():
                self._release(seed, name, inputs)
                if receipt.exists():
                    paths.append(receipt)
            elif any(path.is_relative_to(self.ev.root / "results") for path in inputs):
                # New results may have borrowed a frozen state. It is never a deletion target.
                require(name not in NEW, f"Missing Reviewer 1 state metadata for {name}")
                external = p.state_metadata_path(self.key, seed, name)
                check_metadata(self.ev, seed, name, read(external))
                paths.append(external)
        self._release(seed, BANK, paths)
        return True

    def sweep(self, seed, *, require_complete=False):
        i = p.CALIB_SEEDS.index(seed)
        complete = self.screen(i)
        require(complete or not require_complete, f"Incomplete screen for {self.key}/c{seed}")
        for name in NEW + (STRUCT if seed != 41 else ()) + QUANTIZED_MCQ:
            done = self.variant(seed, name)
            if not done:
                print(f"[cleanup] awaiting {self.key}/{name}/c{seed}")
        self.bank(seed, require_complete=require_complete)
