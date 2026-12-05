# Adapted from SemiBin:
# https://github.com/BigDataBiology/SemiBin/blob/main/SemiBin/utils.py


import json
import os
import subprocess
import tempfile

from .external import ExternalToolError, require
from .fasta import fasta_iter
from .SemiBin_utils import maybe_uncompress

_MARKER_CACHE_SCHEMA_VERSION = 1


def _marker_cache_fingerprint(
    fasta_path, binned_length, orf_finder, prodigal_output_faa
):
    """Build a fingerprint of inputs that affect ``markers.hmmout``.

    Uses (size, mtime_ns) of the FASTA rather than a content hash to keep the
    check O(1) on multi-GB files.
    """
    st = os.stat(fasta_path)
    return {
        "schema_version": _MARKER_CACHE_SCHEMA_VERSION,
        "fasta_abspath": os.path.abspath(fasta_path),
        "fasta_size": st.st_size,
        "fasta_mtime_ns": st.st_mtime_ns,
        "binned_length": int(binned_length),
        "orf_finder": orf_finder,
        "prodigal_output_faa": prodigal_output_faa,
    }


__normalize_marker_trans = {
    "TIGR00388": "TIGR00389",
    "TIGR00471": "TIGR00472",
    "TIGR00408": "TIGR00409",
    "TIGR02386": "TIGR02387",
}


def get_marker(
    hmmout,
    fasta_path=None,
    min_contig_len=None,
    multi_mode: bool = False,
    orf_finder=None,
    contig_to_marker=False,
):
    """Parse HMM output file and return markers"""
    import pandas as pd

    data = pd.read_table(
        hmmout,
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=(0, 3, 5, 15, 16),
        names=["orf", "gene", "qlen", "qstart", "qend"],
    )
    if not len(data):
        return []
    data["gene"] = data["gene"].map(lambda m: __normalize_marker_trans.get(m, m))
    qlen = data[["gene", "qlen"]].drop_duplicates().set_index("gene")["qlen"]

    def contig_name(ell):
        if orf_finder in ["prodigal", "fast-naive"]:
            contig, _ = ell.rsplit("_", 1)
        else:
            contig, _, _, _ = ell.rsplit("_", 3)
        return contig

    data = data.query("(qend - qstart) / qlen > 0.4").copy()
    data["contig"] = data["orf"].map(contig_name)
    if min_contig_len is not None:
        contig_len = {h: len(seq) for h, seq in fasta_iter(fasta_path)}
        data = data[data["contig"].map(lambda c: contig_len[c] >= min_contig_len)]
    data = data.drop_duplicates(["gene", "contig"])

    if contig_to_marker:
        from collections import defaultdict

        marker = data["gene"].values
        contig = data["contig"].values
        sequence2markers = defaultdict(list)
        for m, c in zip(marker, contig):
            sequence2markers[c].append(m)
        return sequence2markers
    else:

        def extract_seeds(vs, sel):
            vs = vs.sort_values()
            median = vs.iloc[len(vs) // 2]

            # SemiBin broke ties by picking the shortest query; replicate that here.
            candidates = vs.index[vs == median]
            c = qlen.loc[candidates].idxmin()  # noqa: F841  (used by the query below)
            r = list(sel.query("gene == @c")["contig"])
            r.sort()
            return r

        if multi_mode:
            data["bin"] = data["orf"].str.split(pat=".", n=0, expand=True)[0]
            counts = data.groupby(["bin", "gene"])["orf"].count()
            res = {}
            for b, vs in counts.groupby(level=0):
                cs = extract_seeds(
                    vs.droplevel(0), data.query("bin == @b", local_dict={"b": b})
                )
                res[b] = [c.split(".", 1)[1] for c in cs]
            return res
        else:
            counts = data.groupby("gene")["orf"].count()
            return extract_seeds(counts, data)


def estimate_seeds(
    fasta_path,
    binned_length,
    num_process,
    multi_mode: bool = False,
    output=None,
    orf_finder: str = "prodigal",
    prodigal_output_faa=None,
):
    """Estimate number of bins from a FASTA file.

    Parameters
    ----------
    fasta_path: path
    binned_length: int (minimal contig length)
    num_process: int (number of CPUs to use)
    multi_mode: bool, optional (if True, treat input as resulting from concatenating multiple files)

    Returns
    -------
    The result of :func:`get_marker` for the computed HMM output.
    """
    import logging

    from .atomicwrite import atomic_write
    from .orffinding import run_orffinder

    logger = logging.getLogger("SemiBin2")
    with tempfile.TemporaryDirectory() as tdir:
        fingerprint = _marker_cache_fingerprint(
            fasta_path, binned_length, orf_finder, prodigal_output_faa
        )
        fasta_path = maybe_uncompress(fasta_path, tdir)
        if output is not None:
            os.makedirs(output, exist_ok=True)
            target_dir = output
            hmm_output = os.path.join(output, "markers.hmmout")
            sidecar = hmm_output + ".json"
            if os.path.exists(hmm_output):
                cached = None
                if os.path.exists(sidecar):
                    try:
                        with open(sidecar) as f:
                            cached = json.load(f)
                    except (OSError, ValueError) as e:
                        logger.warning(
                            f"Could not read marker cache metadata at {sidecar} ({e}); recomputing."
                        )
                if cached == fingerprint:
                    return get_marker(
                        hmm_output,
                        fasta_path,
                        binned_length,
                        multi_mode,
                        orf_finder=orf_finder,
                    )
                if cached is None:
                    logger.warning(
                        f"Found {hmm_output} without matching cache metadata; recomputing markers."
                    )
                else:
                    logger.warning(
                        f"Inputs to marker calling changed since {hmm_output} was written; recomputing markers."
                    )
                os.remove(hmm_output)
                if os.path.exists(sidecar):
                    os.remove(sidecar)
        else:
            target_dir = tdir

        # Looked up before the ORF finder runs, so a missing HMMER is reported
        # at once and by name.
        hmmsearch = require("hmmsearch")
        contig_output = run_orffinder(
            fasta_path,
            num_process,
            tdir,
            orf_finder,
            prodigal_output_faa=prodigal_output_faa,
        )

        hmm_output = os.path.join(target_dir, "markers.hmmout")
        cmd = [
            hmmsearch,
            "--domtblout",
            hmm_output,
            "--cut_tc",
            "--cpu",
            str(num_process),
            os.path.split(__file__)[0] + "/marker.hmm",
            contig_output,
        ]
        with open(os.path.join(tdir, "markers.hmmout.out"), "w") as hmm_out_log:
            try:
                proc = subprocess.run(
                    cmd, stdout=hmm_out_log, stderr=subprocess.PIPE, text=True, check=False
                )
            except OSError as e:
                raise ExternalToolError(f"hmmsearch could not be started: {e}") from e
        if proc.returncode != 0:
            # A half-written table must not be picked up as a cache later.
            if os.path.exists(hmm_output):
                os.remove(hmm_output)
            detail = (proc.stderr or "").strip().splitlines()[-5:]
            raise ExternalToolError(
                f"hmmsearch exited with code {proc.returncode}"
                + (": " + " | ".join(detail) if detail else "")
            )
        if not os.path.exists(hmm_output):
            raise ExternalToolError(
                "hmmsearch finished without an error but wrote no result table "
                f"({hmm_output})"
            )

        if output is not None:
            with atomic_write(hmm_output + ".json", mode="wt", overwrite=True) as f:
                json.dump(fingerprint, f, sort_keys=True)

        return get_marker(
            hmm_output, fasta_path, binned_length, multi_mode, orf_finder=orf_finder
        )
