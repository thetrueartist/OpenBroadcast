"""Format analysis of Maxine model packages (.trtpkg) and similar blobs.

High entropy on its own does not tell compression, serialization and encryption
apart, so this collects several independent observations per file:

- header bytes and the little-endian words they decode to
- per-block Shannon entropy *and* chi-square against a uniform byte
  distribution (cipher output sits near 255 +/- 23 for 256 bins; most
  compressors with entropy coding drift well above that; LZ-only codecs and
  raw data stay far lower in entropy)
- known signatures anywhere in the file: CUDA fatbinary containers, CUDA ELF
  cubins (EM_CUDA), PTX text, zstd / LZ4 / zlib / gzip / xz / zip frames,
  JSON, protobuf-like ONNX markers
- trial decompression of the whole file and at every candidate frame offset
- whether sampled blocks decode as plausible float32 / float16 weights
- printable strings (layer names, TensorRT / Myelin identifiers)
- repeated 16-byte blocks and size alignment (block-cipher hints)
- for several files, which header words they share and which differ

It reads files and writes a report. It does not decrypt, modify, execute or
copy the inputs. The report includes the first 128 bytes of each file and a
sample of short strings; read it before sharing.

    python compat/trtpkg_probe.py <folder-or-files...> --out trtpkg-report
    python compat/trtpkg_probe.py <models> --loader <feature .dll/.so> --out report
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import lzma
import math
import mmap
import re
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

BLOCK = 1 << 16
MODEL_EXT = {".trtpkg", ".engine", ".plan", ".trt", ".onnx", ".bin", ".pkg", ".model"}

SIGNATURES = {
    "cuda_fatbin": re.compile(rb"\x50\xed\x55\xba\x01\x00\x10\x00"),
    "cuda_elf_cubin": re.compile(rb"\x7fELF\x02\x01\x01.{9}\x02\x00\xbe\x00", re.S),
    "ptx_text": re.compile(rb"\.version [0-9]+\.[0-9]+\s+\.target sm_[0-9]+"),
    "zstd_frame": re.compile(rb"\x28\xb5\x2f\xfd"),
    "lz4_frame": re.compile(rb"\x04\x22\x4d\x18"),
    "gzip": re.compile(rb"\x1f\x8b\x08"),
    "xz": re.compile(rb"\xfd7zXZ\x00"),
    "zip_local_header": re.compile(rb"PK\x03\x04"),
    "json_object": re.compile(rb'\{\s*"[A-Za-z_][A-Za-z0-9_ ]{1,40}"\s*:'),
    "onnx_markers": re.compile(rb"onnx\.|ai\.onnx|ir_version|producer_name"),
}
ZLIB_HDR = re.compile(rb"\x78[\x01\x5e\x9c\xda]")
STRUCTURAL = {"cuda_fatbin", "cuda_elf_cubin", "ptx_text", "zip_local_header", "json_object", "onnx_markers"}
COMPRESSED = {"zstd_frame", "lz4_frame", "gzip", "xz"}
# Identifier-like runs only (random bytes produce printable soup, rarely clean identifiers), and keywords
# long enough not to occur by chance.
IDENT_RUN = re.compile(rb"[A-Za-z_][A-Za-z0-9_./:-]{7,119}")
INTERESTING_STRINGS = re.compile(
    rb"(?i)(?<![a-z])(myelin|tensorrt|nvinfer|cask|sm_[0-9]{2,3}|cudnn|cublas|cubin|onnx|"
    rb"conv|matmul|gemm|lstm|attention|layernorm|softmax|sigmoid|relu|weights|bias|kernel|"
    rb"encoder|decoder|encrypt|decrypt|cipher|nonce|sha256|hmac|version)(?![a-z])")


def shannon(counts: np.ndarray, n: int) -> float:
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum())


def chi_square(counts: np.ndarray, n: int) -> float:
    e = n / 256.0
    return float(((counts - e) ** 2 / e).sum())


def block_stats(buf) -> dict:
    n = len(buf)
    ent, chi, means = [], [], []
    arr = np.frombuffer(buf, dtype=np.uint8)
    for off in range(0, n - BLOCK + 1, BLOCK):
        b = arr[off:off + BLOCK]
        c = np.bincount(b, minlength=256).astype(np.float64)
        ent.append(shannon(c, BLOCK))
        chi.append(chi_square(c, BLOCK))
        means.append(float(b.mean()))
    if not ent:  # small file: one block
        c = np.bincount(arr, minlength=256).astype(np.float64)
        ent, chi, means = [shannon(c, n)], [chi_square(c, n)], [float(arr.mean())]
    ent_a, chi_a = np.array(ent), np.array(chi)
    whole = np.bincount(arr, minlength=256).astype(np.float64)
    # serial correlation of adjacent bytes over the first 4 MiB
    s = arr[: 1 << 22].astype(np.float64)
    corr = float(np.corrcoef(s[:-1], s[1:])[0, 1]) if len(s) > 2 and s.std() > 0 else 0.0
    return {
        "blocks": len(ent),
        "entropy_min": round(float(ent_a.min()), 4),
        "entropy_median": round(float(np.median(ent_a)), 4),
        "entropy_max": round(float(ent_a.max()), 4),
        "chi2_median": round(float(np.median(chi_a)), 1),
        "chi2_p10": round(float(np.percentile(chi_a, 10)), 1),
        "chi2_p90": round(float(np.percentile(chi_a, 90)), 1),
        "share_blocks_random_like": round(float(np.mean((ent_a > 7.995) & (chi_a > 180) & (chi_a < 340))), 4),
        "share_blocks_low_entropy": round(float(np.mean(ent_a < 7.0)), 4),
        "whole_file_entropy": round(shannon(whole, n), 5),
        "whole_file_chi2": round(chi_square(whole, n), 1),
        "byte_mean": round(float(arr.mean()), 3),
        "serial_correlation": round(corr, 5),
        "entropy_profile": [round(x, 2) for x in ent[:: max(1, len(ent) // 64)]][:64],
    }


def float_plausibility(buf, samples: int = 64) -> dict:
    """Share of sampled 4 KiB windows that read as sane float32/float16 tensors."""
    n = len(buf)
    if n < 8192:
        return {"float32_like_windows": 0.0, "float16_like_windows": 0.0}
    rng = np.random.default_rng(0)
    offs = rng.integers(0, n - 4096, size=samples) & ~3
    f32_ok = f16_ok = 0
    for o in offs:
        w = bytes(buf[o:o + 4096])
        a = np.frombuffer(w, dtype="<f4")
        a = a[np.isfinite(a)]
        if len(a) > 900 and np.mean((np.abs(a) < 64) & ((np.abs(a) > 1e-7) | (a == 0))) > 0.97:
            f32_ok += 1
        h = np.frombuffer(w, dtype="<f2").astype(np.float32)
        h = h[np.isfinite(h)]
        if len(h) > 1900 and np.mean(np.abs(h) < 64) > 0.97 and np.std(h) > 1e-4:
            f16_ok += 1
    return {"float32_like_windows": round(f32_ok / samples, 3), "float16_like_windows": round(f16_ok / samples, 3)}


def inflates(data: bytes, wbits: int, most: int = 1 << 16) -> bytes:
    """What `data` inflates to (at most `most` bytes), or nothing if that may be chance. Random bytes
    are a short valid stream now and then (one random file of 1.6 MB in four hundred was called
    compressed): a stream counts if it goes on for 4 KiB, or if it ends where the data does, or, with
    zlib's checksum, if it ends at all."""
    d = zlib.decompressobj(wbits)
    out = d.decompress(data, most)
    return out if len(out) >= 4096 or d.eof and (wbits > 0 or not d.unused_data) else b""


def try_decompress(data: bytes) -> list[str]:
    ok = []
    tests = [("zlib", lambda d: inflates(d[:1 << 20], 15)),
             ("raw_deflate", lambda d: inflates(d[:1 << 20], -15)),
             ("gzip", lambda d: zlib.decompressobj(31).decompress(d[:1 << 20], 1 << 16)),
             ("xz/lzma", lambda d: lzma.LZMADecompressor().decompress(d[:1 << 20], 1 << 16)),
             ("bz2", lambda d: bz2.BZ2Decompressor().decompress(d[:1 << 20]))]
    try:
        import zstandard
        tests.append(("zstd", lambda d: zstandard.ZstdDecompressor().decompressobj().decompress(d[:1 << 20])))
    except ImportError:
        pass
    try:
        import lz4.frame
        tests.append(("lz4_frame", lambda d: lz4.frame.LZ4FrameDecompressor().decompress(d[:1 << 20], 1 << 16)))
    except ImportError:
        pass
    for name, fn in tests:
        try:
            out = fn(data)
            if out and len(out) >= 64:
                ok.append(name)
        except Exception:  # noqa: BLE001
            pass
    return ok


def scan_signatures(buf, limit: int = 50) -> dict:
    found = {}
    for name, rx in SIGNATURES.items():
        offs = [m.start() for _, m in zip(range(limit), rx.finditer(buf))]
        if offs:
            found[name] = {"count_first_%d" % limit: len(offs), "offsets": offs[:8]}
    # zlib headers are two bytes and common by chance: keep only those that inflate
    good = []
    for m in ZLIB_HDR.finditer(buf):
        o = m.start()
        if (buf[o] * 256 + buf[o + 1]) % 31:
            continue
        try:
            if len(inflates(bytes(buf[o:o + 65536]), 15, 4096)) >= 256:
                good.append(o)
        except zlib.error:
            pass
        if len(good) >= 8:
            break
    if good:
        found["zlib_stream_inflates"] = {"offsets": good}
    for name in ("zstd_frame", "lz4_frame", "gzip", "xz"):
        if name in found:
            dec = [o for o in found[name]["offsets"] if try_decompress(bytes(buf[o:o + (1 << 20)]))]
            found[name]["offsets_that_decompress"] = dec
    return found


def fatbin_summary(buf) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fatbin_census import MAGIC, parse_entries, KIND
    c = Counter()
    i = 0
    while True:
        i = buf.find(MAGIC, i)
        if i < 0:
            break
        ver, hsz, fsz = struct.unpack_from("<HHQ", buf, i + 4)
        ents = list(parse_entries(buf, i, fsz)) if ver == 1 and hsz == 16 and fsz < len(buf) - i else []
        for kind, arch, _ps, _fl in ents:
            c[f"{KIND[kind]} sm_{arch}"] += 1
        i += 16 + fsz if ents else 4
    return dict(c)


def elf_cubin_archs(buf, limit: int = 2000) -> dict:
    c = Counter()
    for _, m in zip(range(limit), SIGNATURES["cuda_elf_cubin"].finditer(buf)):
        o = m.start()
        try:
            flags = struct.unpack_from("<I", buf, o + 48)[0]
        except struct.error:
            continue
        c[f"sm_{flags & 0xff}" if flags & 0xff else f"flags_{flags:#x}"] += 1
    return dict(c)


def strings_sample(buf, max_items: int = 60) -> dict:
    hits = Counter()
    sample = []
    distinct = set()
    for m in IDENT_RUN.finditer(buf[: 64 << 20]):
        s = m.group(0)
        k = INTERESTING_STRINGS.search(s)
        if k:
            hits[k.group(0).lower().decode()] += 1
            distinct.add(s)
            if len(sample) < max_items:
                sample.append(s.decode("ascii", "replace"))
    total = sum(1 for _ in IDENT_RUN.finditer(buf[: 8 << 20]))
    return {"identifier_runs_in_first_8MB": total, "distinct_keyword_strings": len(distinct),
            "keyword_hits": dict(hits.most_common(30)), "sample": sample}


def repeated_blocks(buf) -> dict:
    n = min(len(buf), 32 << 20) // 16 * 16
    arr = np.frombuffer(buf[:n], dtype=np.uint8).reshape(-1, 16)
    v = arr.view(np.dtype((np.void, 16))).ravel()
    _, counts = np.unique(v, return_counts=True)
    rep = int(counts[counts > 1].sum())
    return {"repeated_16B_blocks": rep, "share": round(rep / max(1, len(v)), 6)}


def header_words(head: bytes) -> list[int]:
    return list(struct.unpack_from("<%dI" % (len(head) // 4), head))


def assess(r: dict) -> list[str]:
    """Plain-language observations. Heuristic; each line states its evidence."""
    out = []
    bs, sig = r["blocks"], r["signatures"]
    if r["fatbin"] or r["elf_cubins"] or "ptx_text" in sig:
        out.append("GPU code is visible in clear: " + ", ".join(
            [*(f"{k} x{v}" for k, v in r["fatbin"].items()), *(f"ELF cubin {k} x{v}" for k, v in r["elf_cubins"].items()),
             *(["PTX text"] if "ptx_text" in sig else [])]))
    if r["float"]["float32_like_windows"] > 0.2 or r["float"]["float16_like_windows"] > 0.2:
        out.append("sampled windows decode as plausible float weights (cleartext tensors likely)")
    if r["decompress_whole_file"]:
        out.append("whole file decompresses as: " + ", ".join(r["decompress_whole_file"]))
    for k in ("zstd_frame", "lz4_frame", "gzip", "xz"):
        if sig.get(k, {}).get("offsets_that_decompress"):
            out.append(f"{k} streams that actually decompress at offsets {sig[k]['offsets_that_decompress'][:4]}")
    if "zlib_stream_inflates" in sig:
        out.append(f"zlib streams inflate at offsets {sig['zlib_stream_inflates']['offsets'][:4]}")
    if r["strings"].get("distinct_keyword_strings", 0) >= 5:
        out.append(f"{r['strings']['distinct_keyword_strings']} distinct readable identifiers, e.g. "
                   + ", ".join(list(r["strings"]["keyword_hits"])[:12]))
    if bs["share_blocks_random_like"] > 0.95 and not out:
        out.append("almost every block is statistically indistinguishable from random (entropy > 7.995 and chi2 "
                   f"median {bs['chi2_median']}), no known frame decompresses and nothing readable was found. "
                   "Consistent with encryption, or compression with an unrecognised codec; the loader's code "
                   "decides which (see --loader)")
    elif bs["entropy_median"] > 7.95 and bs["chi2_median"] > 400:
        out.append(f"high entropy but chi2 median {bs['chi2_median']} is well above the ~255 expected of cipher output: "
                   "typical of entropy-coded compression, not encryption")
    elif bs["share_blocks_low_entropy"] > 0.2:
        out.append(f"{bs['share_blocks_low_entropy']:.0%} of blocks have entropy < 7: structured/serialized data, "
                   "not uniformly encrypted")
    if bs["share_blocks_random_like"] > 0.95 and r["size"] % 16 == 0:
        out.append("size is a multiple of 16 (weak hint only; consistent with block-cipher padding)")
    return out


def probe(path: Path) -> dict:
    with open(path, "rb") as f:
        size = path.stat().st_size
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
        f.seek(0)
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if size else b""
        head = bytes(buf[:128])
        r = {
            "file": str(path), "size": size, "sha256": h.hexdigest(),
            "head_hex": head.hex(), "head_u32": header_words(head[:64]),
            "head_ascii": "".join(chr(b) if 32 <= b < 127 else "." for b in head),
            "blocks": block_stats(buf) if size else {},
            "signatures": scan_signatures(buf) if size else {},
            "fatbin": fatbin_summary(buf) if size else {},
            "elf_cubins": elf_cubin_archs(buf) if size else {},
            "decompress_whole_file": try_decompress(bytes(buf[: 1 << 20])) if size else [],
            "float": float_plausibility(buf) if size else {},
            "strings": strings_sample(buf) if size else {},
            "repeats": repeated_blocks(buf) if size >= 16 else {},
        }
        r["observations"] = assess(r) if size else ["empty file"]
        return r


def compare_headers(results: list[dict]) -> dict:
    if len(results) < 2:
        return {}
    heads = [bytes.fromhex(r["head_hex"]) for r in results]
    common = 0
    while all(len(h) > common for h in heads) and len({h[common] for h in heads}) == 1:
        common += 1
    words = [r["head_u32"] for r in results]
    same = [i for i in range(min(map(len, words))) if len({w[i] for w in words}) == 1]
    diff = {i: [w[i] for w in words] for i in range(min(map(len, words))) if i not in same}
    sizes = [r["size"] for r in results]
    size_fields = {i: v for i, v in diff.items() if any(abs(x - s) < 4096 for x, s in zip(v, sizes))}
    return {"common_prefix_bytes": common, "identical_u32_indices": same, "differing_u32": diff,
            "differing_words_close_to_file_size": size_fields}


def loader_report(path: Path) -> dict:
    data = path.read_bytes()
    rep = {"file": str(path), "size": len(data)}
    crypto_api = re.compile(rb"(BCrypt[A-Za-z]+|NCrypt[A-Za-z]+|Crypt(?:Decrypt|Encrypt|ImportKey|DeriveKey|"
                            rb"AcquireContext)[AW]?|EVP_[A-Za-z_]+|AES_[a-z_]+|mbedtls_[a-z_]+|wc_Aes[A-Za-z]+)")
    rep["crypto_api_refs"] = sorted({m.decode() for m in crypto_api.findall(data)})[:60]
    rep["crypto_words"] = dict(Counter(m.decode().lower() for m in re.findall(
        rb"(?i)\b(aes|gcm|cbc|ctr|chacha|encrypt\w*|decrypt\w*|cipher\w*|nonce|keyblob)\b", data)).most_common(20))
    trt = re.compile(rb"(createInferRuntime\w*|deserializeCudaEngine|IRuntime|getPluginRegistry|"
                     rb"nvinfer_?\d*(?:\.dll|\.so[.\d]*)?|tensorrt_rtx\w*|nvinfer_lean\w*|nvinfer_dispatch\w*|"
                     rb"cudnn\w*\d+|cublas\w*\d+|nvrtc\w*|onnxruntime\w*)")
    rep["runtime_refs"] = dict(Counter(m.decode() for m in trt.findall(data)).most_common(40))
    rep["model_format_strings"] = sorted({m.decode("ascii", "replace") for m in re.findall(
        rb"[\x20-\x7e]{0,60}(?i:trtpkg|engine|plan|package|header|magic|checksum|signature)[\x20-\x7e]{0,60}",
        data)})[:80]
    try:
        import pefile
        if data[:2] == b"MZ":
            pe = pefile.PE(data=data, fast_load=True)
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                                                   pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
            imps = {}
            for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
                for imp in getattr(pe, attr, []):
                    imps[imp.dll.decode()] = [(i.name or b"#%d" % i.ordinal).decode() for i in imp.imports][:80]
            rep["imports"] = imps
    except Exception as e:  # noqa: BLE001
        rep["imports_error"] = str(e)
    return rep


def to_markdown(results: list[dict], cmp: dict, loaders: list[dict]) -> str:
    L = ["# Model package format analysis", ""]
    for r in results:
        b = r["blocks"]
        L += [f"## {Path(r['file']).name}", "",
              f"- size {r['size']:,} bytes, sha256 `{r['sha256'][:16]}…`",
              f"- header: `{r['head_hex'][:64]}` (`{r['head_ascii'][:32]}`)",
              f"- entropy per 64 KiB block: min {b.get('entropy_min')} / median {b.get('entropy_median')} / "
              f"max {b.get('entropy_max')}; chi2 median {b.get('chi2_median')} (p10 {b.get('chi2_p10')}, "
              f"p90 {b.get('chi2_p90')}); random-like blocks {b.get('share_blocks_random_like')}",
              f"- serial correlation {b.get('serial_correlation')}, repeated 16-byte blocks "
              f"{r['repeats'].get('repeated_16B_blocks')}",
              f"- signatures confirmed: {', '.join(k for k, v in r['signatures'].items() if k in STRUCTURAL or v.get('offsets_that_decompress') or k == 'zlib_stream_inflates') or 'none'}; "
              f"short-magic hits that did not decompress (expected by chance in random data): "
              f"{', '.join(k for k, v in r['signatures'].items() if k in COMPRESSED and not v.get('offsets_that_decompress')) or 'none'}",
              f"- fatbin entries: {r['fatbin'] or 'none'}; ELF cubins: {r['elf_cubins'] or 'none'}",
              f"- float-like windows: {r['float']}",
              f"- keyword hits: {r['strings'].get('keyword_hits')}", "", "Observations:", ""]
        L += [f"- {o}" for o in r["observations"]] + [""]
    if cmp:
        L += ["## Across files", "", f"- common header prefix: {cmp['common_prefix_bytes']} bytes",
              f"- identical u32 header words at indices {cmp['identical_u32_indices']}",
              f"- differing words close to file size (length fields?): {cmp['differing_words_close_to_file_size']}", ""]
    for lr in loaders:
        L += [f"## Loader {Path(lr['file']).name}", "",
              f"- crypto API references: {lr['crypto_api_refs'] or 'none'}",
              f"- crypto words (weak evidence: binaries embedding LLVM contain CPU feature names such as 'aes'): "
              f"{lr['crypto_words'] or 'none'}",
              f"- runtime references: {lr['runtime_refs']}",
              f"- imports: {', '.join(lr.get('imports', {}))}", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--loader", action="append", default=[], help="effect library that loads the packages")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    files = []
    for p in map(Path, args.paths):
        if p.is_dir():
            files += sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in MODEL_EXT)
        elif p.is_file():
            files.append(p)
    if not files:
        print("no model files found", file=sys.stderr)
        return 1
    results = [probe(f) for f in files]
    cmp = compare_headers(results)
    loaders = [loader_report(Path(x)) for x in args.loader]
    md = to_markdown(results, cmp, loaders)
    if args.out:
        Path(args.out + ".json").write_text(json.dumps({"files": results, "compare": cmp, "loaders": loaders},
                                                       indent=1, default=str), encoding="utf-8")
        Path(args.out + ".md").write_text(md, encoding="utf-8")
        print(f"wrote {args.out}.json and {args.out}.md")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
