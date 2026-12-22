"""Download the training data from GCS and assemble the per-branch parquets.

For each ``(sample, coverage)`` combo on each genotyping branch this module:

  1. Idempotently downloads the EH JSON (``*.json.gz``) from ``EH_RESULTS_ROOT`` plus the
     tool-independent truth-genotypes TSV (``TRUTH_GENOTYPES_ROOT``, used for the actual truth join,
     shared across a sample's coverages). Both are on the TRExplorer v2.1 catalog.
     A local file is kept only if it is present AND still current; ``_check_freshness`` re-downloads
     any local copy whose bucket object is newer (by last-modified) or whose content (md5) has changed.
  2. Filters the truth-genotypes TSV to primary-contig loci where the sample differs from the
     reference (see ``_load_truth_from_genotypes_tsv``), then extracts per-allele feature rows from
     the JSON via ``eh_json.extract_rows``, keeping only rows at those loci (``eh`` and every feature
     come from the JSON, never a TSV).
  3. Joins the truth on ``(locus_id, allele_rank)`` -- ascending-by-truth-value Short/Long pairing --
     attaching only ``true`` / ``purity``.
  4. Writes one parquet per combo, then assembles + labels + filters into
     ``data/parquet/{quick,full}.parquet``.

Single EH source -- the optimized-streaming run (``EHv5-bw2-optimized``), the variant
deployed in production. Both branches are carved from the SAME run by ``genotyping_branch``
so each expert trains on exactly the subpopulation it is served at deploy time:
  - ``quick`` -- the ``QuickGenotype`` fast-path rows (``genotyping_branch == "quick"``),
    routed to the ``quick`` genotyping_regime.
  - ``full``  -- the full-genotyper FALLBACK rows (``genotyping_branch == "full"``: the loci
    the fast path punted on), routed to ``full_spanning`` / ``full_nonspanning``.

Within one run a locus is either fast-path-called OR fallback (never both), so the two branches
never share a locus row, and ``quick`` / ``full`` are separate experts; cross-coverage repeats of a
locus are held out together by the chromosome-clean CV.

The tables built here hold real data only: the four COMBOS below (HG002 10x/20x/31x + CHM1_CHM13 46x)
plus the 50 samples in PROMOTED_HELDOUT_SAMPLES (54 training sources), which ``main()`` symlinks into
the same subdir so ``assemble_branch``'s glob picks them up. The shipped model also trains on spiked
samples, which ``simulated_expansions/add_to_training_tables.py`` adds in a data folder of its own
(``train_model.sh``). Determinism: no randomness anywhere in the ingestion path.
"""

import argparse
import base64
import bisect
import email.utils
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd

import eh_json
import features

# ExpansionHunter-bw2 (optimized-streaming) results on the TRExplorer v2.1 catalog (5.65M loci), one
# folder per sample label: {EH_RESULTS_ROOT}/{sample_label}/json/<catalog name>.json.gz.
# Re-genotyped on 2026-12-20 with ExpansionHunter-bw2 c1013dc
# (weisburd/str-analysis-with-expansion-hunter@sha256:8961550565a67ea2b17dc781686bc21bc1b38eadc08f469bd237d8c85855e9a0).
EH_RESULTS_ROOT = "gs://tandem-repeat-explorer/tool_genotype_quality/expansion_hunter_v2.1_eh_c1013dc"
# Tool-independent truth on the same catalog, built directly from the dipcall/long-read-assembly
# pipeline, one file per sample (not per sample+coverage -- truth doesn't depend on short-read coverage).
# Never tied to a specific EH run, so it cannot go stale relative to one. It is a copy of the
# str-truth-set-v2 truth pipeline's genotypes on this catalog (filter_vcfs_v2/run_filter_vcf_to_tandem_repeats.py
# with --genotype-catalog-name TRExplorer_v2_1_catalog, str-analysis d32b0ee; the folder's README.txt has the
# details), so the model and the str-truth-set-v2 tool comparisons share one truth pipeline. It lists the
# catalog loci fully inside the sample's DipCall high-confidence regions (5,420,390 for HG00438), hom-ref ones
# included, and leaves out loci overlapping a CenSat region other than ct. A locus is a no call when an
# insertion or deletion at its edge could equally be placed inside or outside it and that would change a
# repeat count. See `_load_truth_from_genotypes_tsv`. The earlier
# truth_genotypes_v2.1_with_upstream_repeat_insertions/ folder (run_truth_genotyping_on_selected_samples.py,
# str-analysis bd68a2a) has neither filter nor those no calls; at loci called in both, HG00438's genotypes agree.
TRUTH_GENOTYPES_ROOT = ("gs://tandem-repeat-explorer/tool_genotype_quality/"
                        "truth_genotypes_v2.1_with_censat_filter_and_boundary_indel_no_calls")
HERE = os.path.dirname(os.path.abspath(__file__))
# The truth genotyper reports the reference length both for a locus that matches the reference and for
# one DipCall could not call, so a truth genotype only counts inside the sample's DipCall
# high-confidence regions. The earlier truth_genotypes_v2.1_with_upstream_repeat_insertions/ release
# left that filter to its readers; TRUTH_GENOTYPES_ROOT's release
# already applies it, so re-applying it locally (`_load_truth_from_genotypes_tsv`) is an independent
# consistency check that also keeps the earlier release usable. This table maps each sample_id to its
# DipCall BED.
HIGH_CONFIDENCE_BEDS_TSV = os.path.join(HERE, "high_confidence_beds.tsv")
# Local checkout used only to compare a downloaded EH JSON's stamped build version against the
# current ExpansionHunter-bw2 HEAD (see ``_check_freshness``). Skipped if not present.
EXPANSIONHUNTER_BW2_REPO = os.path.expanduser("~/code/ExpansionHunter-bw2")
# Files whose changes cannot alter the JSON fields this repo reads: docs, CI workflows, the image digest
# the Docker workflow commits back after each build, the VCF writer (the VCF is a separate output file),
# the example outputs, and the embedded genotype-quality model, which only sets the pOk / pTooShort /
# pTooLong / length-correction annotations that eh_json never reads (shipping a model trained here
# would otherwise make every JSON look stale). A JSON stamped with an older commit still counts as
# current if only these changed since, plus ehunter/CMakeLists.txt when its only changed line names the
# embedded model, or when it was stamped just before the ``_BUILD_ONLY_EH_COMMITS`` (see
# ``_eh_build_is_current``).
# The genotype-quality sources (ehunter/genotype_quality/) and the unit tests are excused for the same
# reason as the embedded model: the former only compute the annotations eh_json never reads, the latter
# are not in the binary. So are the helper scripts in utils/, .gitignore and mode_consistency_and_accuracy_tests.py
# (a test script ExpansionHunter-bw2 no longer tracks), none of which is part of the binary.
_FILES_THAT_DO_NOT_AFFECT_THE_EH_JSON_RE = re.compile(
    r"(\.md$|^\.github/|^docker/sha256\.txt$|^ehunter/io/VcfWriter\.(cpp|hh)$|^example/"
    r"|^ehunter/data/genotype_quality_model[^/]*\.json\.gz$|^ehunter/genotype_quality/|^ehunter/tests/"
    r"|^utils/|^\.gitignore$|^mode_consistency_and_accuracy_tests\.py$)")
_EH_CMAKE_FILE = "ehunter/CMakeLists.txt"
# ExpansionHunter-bw2 commits that only add ways to build the binary (options that all default to OFF),
# so the JSON a default build writes is unchanged: a JSON from the commit just before them counts as one
# from after them (``_past_build_only_commits``).
_BUILD_ONLY_EH_COMMITS = (
    "45c7c07",  # options to build with an installed htslib / Boost or from local source archives
    "ba9ad21",  # static htslib dependencies; option changes in an existing build directory
)
# ExpansionHunter-bw2 commits that change no field eh_json reads: a file changed since a JSON's commit only by these
# doesn't make the JSON stale (``_file_changed_only_by_commits_that_change_no_eh_json_field``).
_EH_COMMITS_THAT_CHANGE_NO_FIELD_EH_JSON_READS = (
    "9d6ee75",  # RunInfo moved before the loci and its timing fields into a trailing RunStats record (Version stays)
    "19ccdeb",  # --sample-id capped at 10,000 characters
    "95979d6",  # the per-contig JSON merge reads one fixed 64 KB window at each end of a temp file
    # Off-target region discovery as a per-variant list, the viewer's labels, and fixes for very short reads and
    # non-ASCII purity input. c1013dc and e590a52 builds wrote identical LocusResults on 84 runs (HG002 chr22 20-30 Mb
    # with the TRExplorer catalog's 22,076 loci, and 41 disease-loci minicrams and spiked samples, both analysis modes).
    "b694ffc", "51205f5", "44b3607", "3c4a9a2", "4e9cd4d",
    # From b44b23a (the spiked samples' build) to c1013dc: a REViewer drawing refactor, seeking-mode far-away mate
    # lookups, the image's libcurl, the bundled disease catalogs and off-target region discovery. The two builds wrote
    # identical LocusResults on the same 84 runs.
    "32e98ba", "db12597", "10f77f7", "63c39b3", "8ea072e",
    "76111a1",  # catalogs/known_disease_loci.* only (FGF14 IntermediateRange); not the TRExplorer catalog
    "a3f2e92",  # embedded the 20261221 genotype-quality model (GQ_MODEL_FILE), whose annotations eh_json doesn't read
    "489d696",  # version 6.0.0: RunInfo gains ProgramVersion, which eh_json doesn't read
)
# JsonWriter.cpp and JsonWriter.hh also write the JSON, so they are excused only when every changed line is blank,
# a // comment, or one of these, none of which changes a field eh_json reads: lines that hand the model its inputs
# (the in-repeat read count, 2026-10-05), and lines that only write the model's pOk / PredictedLengthCorrectionFactor
# annotations (the factor written as 1 where pOk is 0.5 or more, ExpansionHunter-bw2 fd71238).
_EH_JSON_WRITER_FILES = ("ehunter/io/JsonWriter.cpp", "ehunter/io/JsonWriter.hh")
_JSON_WRITER_LINES_THAT_CHANGE_NO_FIELD_EH_JSON_READS = {
    ".numDistinctAlleles = numDistinctAlleles};",
    ".numDistinctAlleles = numDistinctAlleles,",
    ".inrepeatReads = &repeatFindings.countsOfInrepeatReads()};",
    'alleleRecord["PredictedLengthCorrectionFactor"] = round3(pred.lengthCorrectionFactor);',
    'alleleRecord["pOk"] = round3(pred.pOk);',
    "const double writtenPOk = round3(pred.pOk);",
    'alleleRecord["PredictedLengthCorrectionFactor"]',
    "= writtenPOk < 0.5 ? round3(pred.lengthCorrectionFactor) : 1.0;",
    'alleleRecord["pOk"] = writtenPOk;',
}

# Single source: the optimized-streaming run deployed in production. Its QuickGenotype rows feed the
# `quick` branch and its full-genotyper fallback rows feed the `full` branch (the split happens in
# assemble_branch by genotyping_branch). SOURCE_SUBDIR keeps its historical name ("real_quick"); it
# feeds BOTH branches.
SOURCE_SUBDIR = "real_quick"

# (sample, coverage label, sample label of its EH_RESULTS_ROOT folder) -- illumina WGS only. The
# sample label comes from the table the EH runs were launched from, where the full-depth HG002 is plain
# "HG002". Local parquets and downloads stay keyed by "<sample>_<coverage>".
COMBOS = [
    ("HG002", "10x", "HG002_10x"),
    ("HG002", "20x", "HG002_20x"),
    ("HG002", "31x", "HG002"),
    ("CHM1_CHM13", "46x", "CHM1_CHM13"),
]

# Single-coverage 1kGP/HPRC samples that join HG002+CHM1_CHM13 in the training pool, for ancestry/sex
# diversity at large (sparse, single-genome-dominated) allele sizes -- HG002+CHM1_CHM13 alone left
# the full_nonspanning tail overfit to 2 genomes (helps in-sample, hurts on held-out). Their per-allele
# parquets are built by ``heldout.build_sample`` under ``data_eval_43/real_43/`` (historical dir name)
# and ``main()`` symlinks them into the training subdir rather than re-downloading. Disjoint from
# ``heldout.SAMPLES`` so they are not double-counted in the external validation set.
#
# Panel as of 2026-10-01: 50 samples, so the pool is 54 sources with the 4 COMBOS. Drawn from the 138
# 1kGP samples that have a DipCall high-confidence BED, a truth-genotypes TSV and a Broad short-read
# CRAM (plus NA12878, whose short reads live under tool_results instead of the 1kGP CRAM list):
#   - the first 13 are the original promotion (2026-07), one per population of the 43-sample HPRC
#     panel: NA12878 (CEU), HG03492 (PJL), HG00621 (CHS), HG02080 (KHV), HG01106 (PUR),
#     HG01258 (CLM), HG01928 (PEL), HG02055 (ACB), HG02622 (GWD), HG03453 (MSL), HG03125 (ESN),
#     NA18906 (YRI), NA20129 (ASW);
#   - the next 37 were added deterministically for diversity (31 on 2026-09-25, then 6 more on
#     2026-10-01 by extending the same pick sequence, which left the first 31 unchanged): repeatedly take the 1kGP population
#     with the fewest training samples (ties: the larger candidate pool, then name), within it the
#     sex with fewer training samples (HG002 counted as male), and within that the sample with the
#     most autosomal high-confidence bases (assembly-derived sex, chrY >= 500 kb = male). Excluded
#     from the candidates: the 30 previously held-out samples (kept held out so old and new models
#     stay comparable), HG00512 (father of held-out HG00514), and the ten samples of the pOk
#     fast-path diagnosis cohort (HG00738, HG01940, HG01975, HG01993, HG02004, HG02015, HG02074,
#     HG02293, HG03654, HG03942), so the diagnosed defects can be re-measured on them after
#     retraining. Also excluded, from training and held-out alike (updated 2026-09-28), are the
#     samples in str-truth-set-v2's filter_vcfs_v2/samples_excluded_from_downstream_analyses.tsv:
#     HGSVC2 males whose DipCall truth lost almost all of chrX/chrY because their h1/h2 assemblies
#     are not split into X- and Y-carrying haplotypes (8 of them are among the 138: HG00512, HG01505,
#     HG02011, HG02492, HG03065, HG03371, HG03732, NA19650). Result: 15 populations are represented
#     (1 to 5 samples each; IBS, ITU and MXL had only excluded samples), 25 female / 26 male
#     including HG002.
PROMOTED_HELDOUT_SAMPLES = (
    "NA12878", "HG03492", "HG00621", "HG02080", "HG01106", "HG01258", "HG01928",
    "HG02055", "HG02622", "HG03453", "HG03125", "NA18906", "NA20129",
    "HG03804", "HG04228", "HG02615", "HG02135", "HG03710", "HG03927", "HG00408",
    "HG01433", "HG02273", "HG01192", "HG02451", "HG03688", "NA19983", "NA12329",
    "HG02965", "HG02647", "HG02129", "HG03239", "HG03816", "HG00658", "HG01346",
    "HG01934", "HG01074", "HG01960", "HG04204", "HG02841", "HG02071", "HG03669",
    "HG03831", "HG00706", "HG01150", "HG01943", "HG01081", "HG02258", "HG04115",
    "HG03041", "HG02083",
)

VALID_CHROMS = set(str(i) for i in range(1, 23)) | {"X", "Y"}

# Per-source, per-genotyping-regime cap on REPRESENTATIVE rows applied by ``assemble_branch`` (see
# _cap_rows_per_genotyping_regime): 54 sources x 100,000 bounds them at ~5.4M per regime. The
# training-only quota top-up adds up to another 100,000 rows per source (about 30% more in practice,
# e.g. ~7.1M quick rows), which is what train.py loads into memory.
MAX_ALLELES_PER_SOURCE_PER_GENOTYPING_REGIME = 100_000

# The EH-build stamp, read straight out of the decompressed JSON bytes (see _json_eh_version).
_VERSION_RE = re.compile(rb'"Version"\s*:\s*"([^"]*)"')
_VERSION_CARRY_BYTES = 256  # comfortably longer than the longest possible key/value spelling


def _truth_genotypes_tsv_remote(sample):
    return "%s/%s/%s.tandem_repeat_genotypes.tsv.gz" % (TRUTH_GENOTYPES_ROOT, sample, sample)


def _high_confidence_bed_remote(sample):
    """Returns the sample's DipCall high-confidence BED path from ``HIGH_CONFIDENCE_BEDS_TSV``."""
    table = pd.read_table(HIGH_CONFIDENCE_BEDS_TSV)
    paths = table.loc[table["sample_id"] == sample, "high_confidence_bed_path"]
    if len(paths) != 1:
        raise RuntimeError("%s lists %d high-confidence BEDs for %s, expected 1"
                           % (HIGH_CONFIDENCE_BEDS_TSV, len(paths), sample))
    return paths.iloc[0]


def _truth_sources(sample, dl_dir):
    """Returns ``(label, remote, local)`` for the sample's truth TSV and its high-confidence BED,
    both downloaded into ``dl_dir`` (in the form ``_check_freshness`` takes)."""
    remotes = [("truth-genotypes TSV", _truth_genotypes_tsv_remote(sample)),
               ("high-confidence BED", _high_confidence_bed_remote(sample))]
    return [(label, remote, os.path.join(dl_dir, os.path.basename(remote))) for label, remote in remotes]


def _list_json_inputs(sample_label, eh_results_root=None):
    """Lists the sample label's JSON shard paths (prefers a single combined file if present), under
    ``eh_results_root`` (default ``EH_RESULTS_ROOT``)."""
    listing = subprocess.run(["gsutil", "ls", "%s/%s/json/" % (eh_results_root or EH_RESULTS_ROOT, sample_label)],
                             capture_output=True, text=True, check=True).stdout.split()
    jsons = [p for p in listing if p.endswith(".json") or p.endswith(".json.gz")]
    combined = sorted(p for p in jsons if ".shard" not in os.path.basename(p))
    return combined if combined else sorted(p for p in jsons if ".shard" in os.path.basename(p))


def _download(remote_paths, dest_dir):
    """Downloads ``remote_paths`` into ``dest_dir`` (skips files already present, retries).

    Uses a single multi-file ``gcloud storage cp`` (parallelized) and retries the
    whole batch on failure; each retry only re-fetches the still-missing files, so a
    transient bad-hash leaves no partial file and recovers cleanly.
    """
    os.makedirs(dest_dir, exist_ok=True)
    locals_ = [os.path.join(dest_dir, os.path.basename(p)) for p in remote_paths]
    for attempt in (1, 2, 3, 4):
        missing = [r for r, l in zip(remote_paths, locals_) if not os.path.exists(l)]
        if not missing:
            break
        print("    attempt %d: downloading %d/%d file(s) -> %s"
              % (attempt, len(missing), len(locals_), dest_dir))
        subprocess.run(["gcloud", "storage", "cp"] + missing + [dest_dir + os.sep])
    still = [r for r, l in zip(remote_paths, locals_) if not os.path.exists(l)]
    if still:
        raise RuntimeError("failed to download after 4 attempts: %s" % still)
    return locals_


def _gcs_stat(remote_path):
    """Returns ``(md5, mtime)`` for a cloud object from ONE ``gsutil stat`` call.

    Both signals come out of the same output, and ``_check_freshness`` needs both for every cached
    file, so statting twice doubled the network round-trips for no gain (~180 process launches on a
    fully-cached held-out build where ~90 suffice).

    ``md5`` is the base64 hash GCS reports, or None if absent. ``mtime`` is a Unix timestamp,
    preferring the object's ``Update time`` and falling back to ``Creation time`` (an object never
    updated since upload reports only the latter), or None if neither parses.

    A FAILED stat (no network, no credentials, object gone) also yields ``(None, None)``, which
    ``_check_freshness`` cannot distinguish from "unchanged" -- it keeps the local copy. That is the
    right default for a cache check (an unreachable bucket must not delete local data), but it is
    silent, so the failure is printed here.
    """
    result = subprocess.run(["gsutil", "stat", remote_path], capture_output=True, text=True)
    if result.returncode != 0:
        print("    WARNING: `gsutil stat %s` failed (%s); keeping the local copy unchecked"
              % (remote_path, (result.stderr or "").strip().splitlines()[-1:] or "no stderr"),
              flush=True)
        return None, None
    md5, times = None, {}
    for line in result.stdout.splitlines():
        s = line.strip()
        if s.startswith("Hash (md5):"):
            md5 = s.split(":", 1)[1].strip()
            continue
        for key in ("Update time:", "Creation time:"):
            if s.startswith(key):
                try:
                    times[key] = email.utils.parsedate_to_datetime(s.split(":", 1)[1].strip()).timestamp()
                except (TypeError, ValueError, IndexError):
                    pass
    return md5, times.get("Update time:", times.get("Creation time:"))


def _local_md5(path):
    """Returns the base64 md5 hash of a local file, in the same form ``_gcs_stat`` returns."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def _bw2_head_sha():
    """Returns ExpansionHunter-bw2's current short commit sha, or None if that checkout isn't present
    locally (the EH-build-staleness check in ``_check_freshness`` is then skipped)."""
    if not os.path.isdir(EXPANSIONHUNTER_BW2_REPO):
        return None
    result = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _bw2_files_changed_since(sha):
    """Returns the files that differ between ExpansionHunter-bw2 commit ``sha`` and HEAD, or None if
    the local checkout does not know ``sha`` (e.g. ``"unknown"``, or a commit not yet pulled)."""
    result = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "diff", "--name-only", sha, "HEAD", "--"],
                            capture_output=True, text=True)
    return result.stdout.split() if result.returncode == 0 else None


def _eh_build_is_current(version, head):
    """Returns True iff a JSON stamped with ``version`` came from a build equivalent to ``head``: the
    same commit, or one from which only files that cannot affect the JSON have changed since. ``version``
    is first moved past any ``_BUILD_ONLY_EH_COMMITS`` that directly follow it."""
    if version == head:
        return True
    if not version:
        return False
    version = _past_build_only_commits(version)
    changed = _bw2_files_changed_since(version)
    if changed is None:
        return False
    return all(_FILES_THAT_DO_NOT_AFFECT_THE_EH_JSON_RE.search(f)
               or (f == _EH_CMAKE_FILE and _cmake_change_only_swaps_the_embedded_model(version))
               or (f in _EH_JSON_WRITER_FILES and _json_writer_change_leaves_the_eh_json_fields_unchanged(version, f))
               or _file_changed_only_by_commits_that_change_no_eh_json_field(version, f)
               for f in changed)


def _file_changed_only_by_commits_that_change_no_eh_json_field(sha, path):
    """Returns True iff every ExpansionHunter-bw2 commit that changed ``path`` after ``sha`` (up to HEAD) is one of
    ``_EH_COMMITS_THAT_CHANGE_NO_FIELD_EH_JSON_READS``. False if git fails."""
    result = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "log", "--format=%H", f"{sha}..HEAD", "--",
                             path], capture_output=True, text=True)
    commits = result.stdout.split()
    return result.returncode == 0 and bool(commits) and all(
        commit.startswith(_EH_COMMITS_THAT_CHANGE_NO_FIELD_EH_JSON_READS) for commit in commits)


def _past_build_only_commits(sha):
    """Returns the ExpansionHunter-bw2 commit whose build writes the same JSON as ``sha``'s: ``sha``
    moved forward through each ``_BUILD_ONLY_EH_COMMITS`` whose only parent is the commit reached so far.

    Only a direct child is followed, so the result's tree is exactly ``sha``'s plus the build-only
    changes, and every later change is still judged by ``_eh_build_is_current``. Returns ``sha`` itself
    when no build-only commit follows it or git fails.
    """
    children = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "log", "--no-walk", "--format=%H %P"]
                              + list(_BUILD_ONLY_EH_COMMITS), capture_output=True, text=True)
    resolved = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "rev-parse", "--verify", "--quiet",
                               sha + "^{commit}"], capture_output=True, text=True)
    if children.returncode != 0 or resolved.returncode != 0:
        return sha
    child_of = {}
    for line in children.stdout.splitlines():
        commit, *parents = line.split()
        if len(parents) == 1:
            child_of[parents[0]] = commit
    current = resolved.stdout.strip()
    while current in child_of:
        current = child_of[current]
    return current


def _changed_lines_since(sha, path):
    """Returns the lines of ``path`` added or removed between ExpansionHunter-bw2 ``sha`` and HEAD, or
    None if git fails. Only lines inside a hunk count, so a file header (``--- a/...`` / ``+++ b/...``)
    is skipped but a changed source line such as ``++i;`` is kept."""
    result = subprocess.run(["git", "-C", EXPANSIONHUNTER_BW2_REPO, "diff", "-U0", sha, "HEAD", "--",
                             path], capture_output=True, text=True)
    if result.returncode != 0:
        return None
    lines, in_hunk = [], False
    for line in result.stdout.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line[:1] in ("+", "-"):
            lines.append(line[1:])
    return lines


def _cmake_change_only_swaps_the_embedded_model(sha):
    """Returns True iff every line of ehunter/CMakeLists.txt changed between ExpansionHunter-bw2 commit
    ``sha`` and HEAD is the ``set(GQ_MODEL_FILE ...)`` line that names the embedded model."""
    changed_lines = _changed_lines_since(sha, _EH_CMAKE_FILE)
    return changed_lines is not None and all(
        line.strip().startswith("set(GQ_MODEL_FILE ") for line in changed_lines)


def _json_writer_change_leaves_the_eh_json_fields_unchanged(sha, path):
    """Returns True iff every line of ``path`` (one of ``_EH_JSON_WRITER_FILES``) changed between
    ExpansionHunter-bw2 commit ``sha`` and HEAD is blank, a ``//`` comment, or in
    ``_JSON_WRITER_LINES_THAT_CHANGE_NO_FIELD_EH_JSON_READS``."""
    changed_lines = _changed_lines_since(sha, path)
    return changed_lines is not None and all(
        not line.strip() or line.strip().startswith("//")
        or line.strip() in _JSON_WRITER_LINES_THAT_CHANGE_NO_FIELD_EH_JSON_READS for line in changed_lines)


def _json_eh_version(path):
    """Returns the short commit sha of the ExpansionHunter-bw2 build that produced a JSON shard.

    Current builds stamp it in ``RunInfo.Version``; older builds put it in ``SampleParameters.Version``
    (checked as a fallback). Absent entirely on builds that predate the stamping (before 2026-07-01);
    ``"unknown"`` if the build couldn't capture its own commit sha (e.g. a Docker build without
    ``.git`` in the build context).

    Scans the decompressed bytes for the key instead of parsing the JSON: these shards are ~90 MB
    gzipped and ``json.load`` cost 9 seconds and 3.3 GB of RSS to retrieve a 7-character string,
    which the freshness check pays once per shard on every run. The LAST match wins, which reproduces
    the RunInfo-over-SampleParameters preference (ExpansionHunter wrote ``SampleParameters`` at the
    head of the file and ``RunInfo`` at the end until 2026-11-03; it now writes ``RunInfo`` right after
    ``SampleParameters``, which no longer has a ``Version``) while still finding the fallback in an old
    shard that has only ``SampleParameters``. ``Version`` appears nowhere else in EH's output.
    """
    op = gzip.open if path.endswith(".gz") else open
    found, carry = None, b""
    with op(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            block = carry + chunk
            matches = _VERSION_RE.findall(block)
            if matches:
                found = matches[-1].decode()
            # Keep a tail long enough that a key/value split across the chunk boundary still matches.
            carry = block[-_VERSION_CARRY_BYTES:]
    return found


def assert_eh_build_matches(desc, labelled_json_paths):
    """Exits nonzero if any EH output JSON was produced by a build other than ExpansionHunter-bw2 HEAD.

    A JSON stamped with an older commit still passes when every file changed between that commit and
    HEAD is one that cannot change the JSON (``_FILES_THAT_DO_NOT_AFFECT_THE_EH_JSON_RE``): README
    edits, the digest commit the Docker workflow pushes after each build, and VCF-only changes land on
    top of the commit the image was built from, and would otherwise make every current JSON look stale.

    ``labelled_json_paths`` is a list of ``(label, path)``. A mismatch means the calls in that JSON came
    from a different EH build, which matters beyond provenance: a build can change what an existing
    field MEANS without changing its name (the ``genotype_quality_model_update`` branch redefined
    ``LocusResults.Coverage`` for the optimized-streaming fast path, and ``coverage`` is a model
    feature). No re-download fixes that -- EH has to be re-run -- so this is a hard refusal.

    Skipped entirely when the ExpansionHunter-bw2 checkout is not present locally (``_bw2_head_sha``
    returns None), since there is then nothing to compare against.

    NOTE: the sha is stamped into the binary by CMake at CONFIGURE time, so a rebuild inside an
    existing build directory reports whatever sha that directory was configured with. Re-run ``cmake``
    before generating JSONs meant for training.
    """
    head = _bw2_head_sha()
    if not head:
        return
    stale = [(label, _json_eh_version(path)) for label, path in labelled_json_paths]
    stale = [(label, version) for label, version in stale if not _eh_build_is_current(version, head)]
    if not stale:
        return
    print("\n=== STALE EH BUILD: %s ===" % desc)
    for label, version in stale:
        print("  - %s: produced by EH build %r, current ExpansionHunter-bw2 HEAD is %r"
              % (label, version, head))
    print("  refusing to proceed -- regenerate these JSONs with the current ExpansionHunter-bw2 "
          "build, or remove the local ExpansionHunter-bw2 checkout to skip this check.")
    sys.exit(1)


def _check_freshness(desc, sources):
    """Auto-refreshes stale local downloads and refuses only on an unfixable EH-build mismatch.

    ``sources`` is a list of ``(label, remote_path, local_path)``. For each entry whose ``local_path``
    already exists (a first-time download needs no check -- ``_download`` fetches the current bucket
    version), two signals are evaluated:

    1. Cache staleness: the local copy is out of date if its md5 no longer matches the bucket object's,
       OR the bucket object's last-modified time is newer than the local file's mtime. Such files are
       DELETED here so the subsequent ``_download`` re-fetches (overwrites with) the current bucket
       version -- an automatic update, no prompt. (Re-downloading a file also means its about-to-be-
       overwritten build sha is not judged below.)
    2. EH-build staleness, via ``assert_eh_build_matches`` (labels starting with ``"json"``, and only
       for files being KEPT -- not the ones already scheduled for re-download, whose sha is about to
       be overwritten). Files that do NOT exist locally yet are skipped here and checked by the caller
       AFTER ``_download``, since a first download can just as easily land a JSON from the wrong EH
       build as a cached one can.

    Returns the number of stale local files removed for re-download (0 if none). No caller needs it
    to trigger a rebuild -- with the local file gone, ``_parquet_reusable`` falls back to comparing the
    cloud versions against the ones recorded at build time, and the changed object fails that -- so it
    is reported for logging and for the tests that assert on the refresh decision.
    """
    redownload, keep_json = [], []
    for label, remote, local in sources:
        if not os.path.exists(local):
            continue
        remote_md5, cloud_mtime = _gcs_stat(remote)
        if (remote_md5 and remote_md5 != _local_md5(local)) or \
                (cloud_mtime is not None and cloud_mtime > os.path.getmtime(local)):
            redownload.append((label, local))
            continue  # being overwritten -- don't judge its stale build sha
        if label.startswith("json"):
            keep_json.append((label, local))
    if redownload:
        print("  refreshing %d stale local file(s) (bucket newer or content changed): %s"
              % (len(redownload), ", ".join(l for _, l in redownload)), flush=True)
        for _, local in redownload:
            os.remove(local)
    assert_eh_build_matches(desc, keep_json)
    return len(redownload)


def _eh_run_only_hail_batch_rebuilds(path):
    """Returns the results root of the EH run that the per-source parquet ``path`` (after resolving symlinks) was
    extracted from, when its record of sources (``_record_sources_and_remove_downloads``) rules out the local builders,
    else None.

    The local builders (``dataset.py``, ``heldout.py``) read only ``EH_RESULTS_ROOT``'s JSONs and refuse an EH build
    that no longer counts as current against ExpansionHunter-bw2 HEAD (``assert_eh_build_matches``; not judged when
    that checkout is absent), so a record naming another run's JSONs or such a build leaves only
    ``build_per_source_parquets_on_hail_batch.py``. Every JSON shard of a source is in its run's
    ``<root>/<sample label>/json/`` folder, so the record names one root.
    """
    record_path = _sources_record_path(os.path.realpath(path))
    if not os.path.exists(record_path):
        return None
    with open(record_path) as f:
        eh_build_by_json = json.load(f).get("eh_build_by_json", {})
    roots = {remote.rsplit("/", 3)[0] for remote in eh_build_by_json}
    head = _bw2_head_sha()
    if roots - {EH_RESULTS_ROOT} or (head and not all(_eh_build_is_current(version, head)
                                                      for version in set(eh_build_by_json.values()))):
        return roots.pop()
    return None


def _hail_batch_rebuild_commands(eh_results_root, data_dir, heldout_data_dir):
    """Returns the commands, each in backquotes, that rebuild the per-source parquets of the EH run under
    ``eh_results_root`` on Hail Batch and download them into ``data_dir`` and ``heldout_data_dir``, followed by the
    homopolymer hand-off steps that build the training tables from them (README.md's Building the training tables).

    The build passes ``--force-build-step``, since its jobs skip every source whose parquet is already in the run's
    cloud folder.
    """
    option = "" if eh_results_root == EH_RESULTS_ROOT else " --eh-results-root %s" % eh_results_root
    return ("`python3 build_per_source_parquets_on_hail_batch.py --no-wait --force-build-step%s`, then (after its jobs) "
            "`python3 build_per_source_parquets_on_hail_batch.py --download%s --data-dir %s --heldout-data-dir %s`, "
            "then the homopolymer hand-off steps of README.md's Building the training tables"
            % (option, option, data_dir, heldout_data_dir))


def rebuild_command_for(path, keep_hom_ref_loci=False):
    """Returns the command that actually rebuilds ``path``.

    The two builders write to different trees and neither can rebuild the other's output, so a
    message that names one command unconditionally sends the reader to a no-op: ``heldout.py`` writes
    only ``<data_eval_43>/real_43/<sample>.parquet``, while the training-combo parquets under
    ``data/<SOURCE_SUBDIR>/`` come only from ``dataset.py``. The command names the data folder that owns
    ``path`` (after resolving symlinks), so it rebuilds that file rather than the builder's default tree.
    A parquet built with the hom-ref loci gets ``--keep-hom-ref-loci``, or the rebuild would replace it with
    a variant-only one, and so does a folder with the all-loci population, whose assembly needs it, and any parquet
    when ``keep_hom_ref_loci`` is True (the all-loci assembly needs a variant-only parquet rebuilt with them). A
    training combo's rebuild is followed by the marking and assembly commands
    (``_build_mark_and_assemble_commands``), assembling the training populations the folder already has; no
    ``--force``, since a plain run already rebuilds an off-contract per-source parquet (``_parquet_reusable``). A
    spiked sample's parquet (``is_spiked_sample``) comes from
    ``simulated_expansions/spike_in_expansions.py tables`` in its work folder (the one holding its ``tables/`` or
    ``tables_seeking/`` folder, named in the command, so each work folder gets a command of its own), with
    ``--analysis-mode seeking`` for one in a ``tables_seeking/`` folder (where that mode's tables, named for it, are
    written), and one built with the
    homopolymer hand-off fix (``built_with_homopolymer_handoff_fix``) from
    ``build_per_source_parquets_with_homopolymer_handoff_fix.py`` (the plain builders would replace it
    with a plain e90307c table). One whose record of sources names another EH run's JSONs, or an EH build the local
    builders refuse (``_eh_run_only_hail_batch_rebuilds``), is rebuilt from its run on Hail Batch, downloaded into the
    folder that owns it and handed to the homopolymer hand-off steps (``_hail_batch_rebuild_commands``).
    """
    real_path = os.path.realpath(path)
    subdir = os.path.dirname(real_path)
    data_dir = os.path.dirname(subdir)
    sample = os.path.splitext(os.path.basename(path))[0]
    heldout_tree = os.path.basename(subdir) == "real_43"
    keep_hom_ref_loci = keep_hom_ref_loci or parquet_keeps_hom_ref_loci(path)
    if is_spiked_sample(sample):
        return ("python3 simulated_expansions/spike_in_expansions.py tables --work-dir %s%s, then train_model.sh (or "
                "simulated_expansions/add_to_training_tables.py)"
                % (data_dir if os.path.basename(subdir) in ("tables", "tables_seeking")
                   else "<the work folder of its spiked samples>",
                   " --analysis-mode seeking" if os.path.basename(subdir) == "tables_seeking" else ""))
    if built_with_homopolymer_handoff_fix(path):
        return ("python3 build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly %s %s <the other "
                "output folder and the --current-*/--old-* folders it was built from> (after rebuilding the per-source "
                "parquets it reads), as in README.md's Building the training tables"
                % ("--out-heldout-data-dir" if heldout_tree else "--out-data-dir", data_dir))
    eh_results_root = _eh_run_only_hail_batch_rebuilds(real_path)
    if eh_results_root:
        return _hail_batch_rebuild_commands(eh_results_root, *(("<its training data folder>", data_dir) if heldout_tree
                                                               else (data_dir, "<its held-out data folder>")))
    if heldout_tree:
        return ("python3 heldout.py --build-only --force --data-dir %s%s --samples %s"
                % (data_dir, " --keep-hom-ref-loci" if keep_hom_ref_loci else "", sample))
    populations = [p for p, s in BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION.items()
                   if os.path.isdir(os.path.join(data_dir, s))]
    return _build_mark_and_assemble_commands(data_dir, keep_hom_ref_loci or "all_loci" in populations, populations)


def rebuild_commands_by_builder(paths, keep_hom_ref_loci=False):
    """Renders ``paths`` grouped by their ``rebuild_command_for`` (with ``keep_hom_ref_loci``), as
    ``<n> parquet(s) (e.g. <up to 3 of them>) -- rebuild with: <command>`` items joined by "; ", so a command that
    rebuilds many of them (a data folder's, or the spiked samples') is named once."""
    paths_by_command = {}
    for path in paths:
        paths_by_command.setdefault(rebuild_command_for(path, keep_hom_ref_loci), []).append(path)
    return "; ".join("%d parquet(s) (e.g. %s) -- rebuild with: %s"
                     % (len(command_paths), ", ".join(command_paths[:3]), command)
                     for command, command_paths in paths_by_command.items())


def rebuild_instructions_by_complaint(complaints):
    """Renders ``{path: complaint}`` as one ``\\n  - <complaint>: <its paths' rebuild_commands_by_builder>`` line per
    distinct complaint, so a complaint and command that many parquets share (e.g. every per-source parquet after an
    ``EXTRACTION_VERSION`` change) are named once."""
    paths_by_complaint = {}
    for path, complaint in sorted(complaints.items()):
        paths_by_complaint.setdefault(complaint, []).append(path)
    return "".join("\n  - %s: %s" % (complaint, rebuild_commands_by_builder(paths))
                   for complaint, paths in paths_by_complaint.items())


# The version of the rows and values the extraction (``extract_rows_and_join_truth``, with ``eh_json.extract_rows``)
# gives, which ``extract_rows_and_join_truth`` records under EXTRACTION_VERSION_ATTR in the table's ``attrs`` (pandas
# writes them into the parquet's metadata) and ``assemble_branch`` records in the branch parquets. A parquet that
# records another version, or none, can hold other rows than one extracted now (e.g. two no-call rows at a hemizygous
# locus, where ``eh_json._no_call_rows`` gives one), so ``parquet_contract_complaint`` refuses it. Increase it whenever
# the extraction changes the rows or values it gives.
EXTRACTION_VERSION_ATTR = "extraction_version"
EXTRACTION_VERSION = 1


def parquet_contract_complaint(path):
    """Returns why a cached parquet no longer matches the current feature contract, or None if it does.

    Four things go stale without any upstream file changing, so an mtime comparison cannot see them:

    - a column the contract has since gained (``features.missing_feature_columns``),
    - ``has_own_quality_metrics``, which is not a feature but decides which rows
      ``label_and_filter`` keeps, so a parquet without it silently trains on alleles
      ExpansionHunter never scores,
    - float32 feature columns, left by the pipeline that downcast every float64 column before
      writing. ``features.build_matrix`` now refuses those, because the C++ scorer feeds the model
      full doubles and training on quantized values puts tree thresholds ~1 float32 ULP away from
      what inference sees, and
    - an extraction version other than ``EXTRACTION_VERSION`` recorded in its metadata, or none.

    All four are rebuild-able, so reporting them here lets the normal (no ``--force``) run fix itself
    instead of failing several steps later with an assertion that names neither the file nor the fix.
    """
    import pyarrow.parquet as pq  # local: only the parquet-facing callers need this dependency

    missing = features.missing_feature_columns([path]).get(path)
    if missing:
        return "missing feature column(s) %s" % missing
    if "has_own_quality_metrics" not in set(pq.ParquetFile(path).schema.names):
        return ("missing the has_own_quality_metrics column, so the second genotype copy of every "
                "homozygous call (an allele ExpansionHunter never scores) cannot be filtered out")
    contract = set(features.FULL_FEATURES)
    narrowed = sorted(f.name for f in pq.ParquetFile(path).schema_arrow
                      if f.name in contract and str(f.type) == "float")
    if narrowed:
        return ("%d feature column(s) are float32 (e.g. %s); training requires float64 end to end"
                % (len(narrowed), ", ".join(narrowed[:3])))
    version = pd.read_parquet(path, columns=[]).attrs.get(EXTRACTION_VERSION_ATTR)
    if version != EXTRACTION_VERSION:
        return ("its metadata records extraction version %s, not %d (EXTRACTION_VERSION), so its rows can differ from "
                "the ones extracted now (e.g. two no-call rows at a hemizygous locus)" % (version, EXTRACTION_VERSION))
    return None


def _sources_record_path(out_path):
    """Returns the path of the record of which cloud objects ``out_path`` was built from."""
    return out_path + ".sources.json"


def _cloud_versions(sources):
    """Returns ``{remote: [md5, mtime]}`` (from ``_gcs_stat``) for each ``(label, remote, local)`` source."""
    return {remote: list(_gcs_stat(remote)) for _, remote, _ in sources}


def _record_sources_and_remove_downloads(out_path, sources, cloud_versions):
    """Records what the just-written ``out_path`` was built from, then deletes the downloaded copies.

    One sample's EH JSON on the v2.1 catalog is ~0.7GB gzipped, so keeping all 135 would need ~95GB of
    local disk. Once the parquet exists the downloads are only needed to tell whether it is still
    current, which the record answers (see ``_parquet_reusable``). It holds ``cloud_versions``, the
    ``_cloud_versions`` taken BEFORE the download (so an object replaced mid-build is not recorded as
    the one the parquet was built from), and the EH build stamp of every JSON shard, which
    ``_parquet_reusable`` re-checks against ExpansionHunter-bw2 HEAD once the JSONs are gone.

    If any cloud version is unknown (``[None, None]``, a failed ``gsutil stat``), nothing is recorded,
    any record left by an earlier build of ``out_path`` is deleted (it describes a parquet that was just
    replaced) and the downloads are kept, so the parquet's reuse is judged from the local copies instead.
    """
    if [None, None] in cloud_versions.values():
        print("    WARNING: could not stat every source in the cloud; keeping the downloads for %s"
              % os.path.basename(out_path), flush=True)
        if os.path.exists(_sources_record_path(out_path)):
            os.remove(_sources_record_path(out_path))
        return
    record = {"cloud_versions": cloud_versions,
              "eh_build_by_json": {remote: _json_eh_version(local) for label, remote, local in sources
                                   if label.startswith("json")}}
    with open(_sources_record_path(out_path), "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    for _, _, local in sources:
        if os.path.exists(local):
            os.remove(local)


def _parquet_reusable(out_path, sources, force):
    """Returns True iff the cached per-combo/per-sample parquet can be reused as-is.

    ``sources`` is the list of ``(label, remote, local)`` the parquet is built from (EH JSON shards,
    truth TSV, high-confidence BED). Reuse requires: not ``force``, the parquet exists, it still
    satisfies the current feature contract (``parquet_contract_complaint``), and its sources are
    unchanged, judged one of two ways:

    - every local copy still exists and none is newer than the parquet. If ``_check_freshness`` just
      deleted a stale local copy, it is missing and the parquet is rebuilt.
    - otherwise (the builders delete the downloads once the parquet is written, see
      ``_record_sources_and_remove_downloads``), the cloud version of every source still equals the
      one recorded when the parquet was built, and every recorded EH build stamp still counts as
      current against ExpansionHunter-bw2 HEAD (``_eh_build_is_current``; skipped, as in
      ``assert_eh_build_matches``, when that checkout is not present). A missing or older-format
      record, a different set of sources, a failed ``gsutil stat`` (``[None, None]``) or a stale EH
      build all mean rebuild; the rebuild re-downloads the JSON, where ``assert_eh_build_matches``
      refuses a stale one.
    """
    if force or not os.path.exists(out_path):
        return False
    locals_ = [local for _, _, local in sources]
    if all(os.path.exists(local) for local in locals_):
        if os.path.getmtime(out_path) < max((os.path.getmtime(local) for local in locals_), default=0):
            return False
    else:
        record_path = _sources_record_path(out_path)
        if not os.path.exists(record_path):
            return False
        with open(record_path) as f:
            recorded = json.load(f)
        current = _cloud_versions(sources)
        if [None, None] in current.values() or recorded.get("cloud_versions") != current:
            print("    rebuilding %s: its sources changed in the cloud since it was built, or could not "
                  "be checked" % os.path.basename(out_path))
            return False
        if "eh_build_by_json" not in recorded:
            return False
        head = _bw2_head_sha()
        stale = [version for version in recorded["eh_build_by_json"].values()
                 if head and not _eh_build_is_current(version, head)]
        if stale:
            print("    rebuilding %s: built from EH build(s) %s, which no longer count as current "
                  "against ExpansionHunter-bw2 HEAD %s" % (os.path.basename(out_path), stale, head))
            return False
    complaint = parquet_contract_complaint(out_path)
    if complaint:
        print("    rebuilding %s: %s" % (os.path.basename(out_path), complaint))
        return False
    return True


def _inside_high_confidence_regions(chrom, start_0based, end, bed_path):
    """Returns a boolean array: is each interval wholly inside a single region of ``bed_path``?

    DipCall's regions are disjoint, so it is enough to find the last region starting at or before the interval and check that
    it also covers the interval's end. ``chrom`` must use the BED's naming (both use ``chr``).
    """
    bed = pd.read_csv(bed_path, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"],
                      dtype={"chrom": str}, compression="infer").sort_values(["chrom", "start"])
    chrom, start_0based, end = np.asarray(chrom), np.asarray(start_0based), np.asarray(end)
    inside = np.zeros(len(chrom), dtype=bool)
    for name, regions in bed.groupby("chrom"):
        on_chrom = chrom == name
        starts, ends = regions["start"].to_numpy(), regions["end"].to_numpy()
        index = np.searchsorted(starts, start_0based[on_chrom], side="right") - 1
        inside[on_chrom] = (index >= 0) & (end[on_chrom] <= ends[np.maximum(index, 0)])
    return inside


def _loci_eh_skips_for_read_length(start_0based, end, motif, read_length):
    """Returns a boolean mask of the loci ExpansionHunter drops for reads of ``read_length`` bp.

    Mirrors filterLociByReadLength in ExpansionHunter-bw2's ehunter/app/ExpansionHunter.cpp: a locus is
    skipped when its reference region is wider than 2x the read length, or its motif is longer than
    half the read length.
    """
    return ((end - start_0based) > 2 * read_length) | (motif.str.len() > read_length / 2)


# The columns of a truth-genotypes TSV (TRUTH_GENOTYPES_ROOT) that _load_truth_from_genotypes_tsv reads.
TRUTH_GENOTYPES_TSV_COLUMNS = ["LocusId", "Chrom", "Start0Based", "End", "Motif", "NumRepeatsInReference",
                               "NumRepeatsShortAllele", "NumRepeatsLongAllele",
                               "RepeatPurityShortAllele", "RepeatPurityLongAllele"]


def _load_truth_from_genotypes_tsv(tsv_path, high_confidence_bed_path, eh_read_length=None,
                                   build_truth_by_locus=False):
    """Loads the tool-independent truth-genotypes TSV (see ``TRUTH_GENOTYPES_ROOT``), keeps the loci
    the model trains on, and reshapes them from wide (Short/Long allele columns) to long.

    Built directly from the dipcall/long-read-assembly pipeline on the same catalog EH genotyped, and
    never tied to a specific EH run, so it cannot go stale relative to one. It lists nearly every
    catalog locus, most of them hom-ref. Two filters apply: (a) primary-assembly contigs (chr1-22, X,
    Y) with parseable repeat counts, wholly inside one of the sample's DipCall high-confidence regions
    (``high_confidence_bed_path``; outside them a reference-length truth call cannot be told apart from
    a locus DipCall could not call, see ``HIGH_CONFIDENCE_BEDS_TSV``), which defines the truth loci EH
    is expected to have genotyped (see ``_assert_catalog_agreement``), and then (b) *variant* loci
    only -- a locus whose Short AND Long alleles both equal the reference is hom-ref and is dropped,
    so training covers the same kind of loci as with the earlier variant-only catalogs.

    ``eh_read_length``, when given, also leaves out of ``truth_locus_ids`` the loci EH skips for reads
    of that length (``_loci_eh_skips_for_read_length``): they never get a JSON record, so counting them
    would make every sample look like a catalog mismatch.

    HOM/HEMI rows have ``NumRepeatsShortAllele == NumRepeatsLongAllele``, so every kept locus yields exactly two allele
    rows: ``allele_rank=0`` from the Short columns, ``allele_rank=1`` from the Long columns
    (ascending-by-truth-value pairing). Duplicate LocusId rows are collapsed via ``drop_duplicates``
    before filtering. A leading ``chr`` is stripped from every LocusId (EH's v2.1 LocusIds have none).

    Returns:
        A ``(truth_df, truth_locus_ids, truth_by_locus)`` tuple. ``truth_df`` holds the variant loci in the
        ``{LocusId, allele_rank, true, purity}`` contract ``_join_truth`` expects;
        ``truth_locus_ids`` is the set of LocusIds passing filter (a), hom-ref loci included.
        ``truth_by_locus`` is ``{locus_id: (reference_repeats, is_hom_ref, short_purity, long_purity)}`` over
        ``truth_locus_ids`` with ``build_truth_by_locus``, else None.
    """
    df = pd.read_csv(tsv_path, sep="\t", compression="gzip", usecols=TRUTH_GENOTYPES_TSV_COLUMNS,
                     dtype={"LocusId": str, "Chrom": str}).drop_duplicates("LocusId")
    df["LocusId"] = df["LocusId"].str.replace(r"^chr", "", regex=True)

    # Primary contigs with parseable repeat counts inside the high-confidence regions, then variant
    # (non-hom-ref) loci only. NaN ref/short/long -> not parseable.
    n0 = len(df)
    # ANALYSIS_OK[imputation]: nothing is imputed -- errors="coerce" turns an unparseable repeat
    # count into NaN precisely so the `parseable` mask below drops that locus, mirroring the EH
    # catalog-generation filter. No NaN survives into any downstream value.
    ref = pd.to_numeric(df["NumRepeatsInReference"], errors="coerce")
    short_n = pd.to_numeric(df["NumRepeatsShortAllele"], errors="coerce")
    long_n = pd.to_numeric(df["NumRepeatsLongAllele"], errors="coerce")
    primary = df["Chrom"].astype(str).str.replace(r"^chr", "", regex=True).isin(VALID_CHROMS)
    parseable = ref.notna() & short_n.notna() & long_n.notna()
    variant = ~((short_n == ref) & (long_n == ref))
    confident = _inside_high_confidence_regions(df["Chrom"], df["Start0Based"], df["End"],
                                                high_confidence_bed_path)
    genotyped_by_eh = (~_loci_eh_skips_for_read_length(df["Start0Based"], df["End"], df["Motif"], eh_read_length)
                       if eh_read_length else pd.Series(True, index=df.index))
    truth_mask = primary & parseable & confident & genotyped_by_eh
    truth_locus_ids = set(df.loc[truth_mask, "LocusId"])
    truth_by_locus = None
    if build_truth_by_locus:
        # ANALYSIS_OK[imputation]: an unparseable purity stays NaN, as for the variant loci below.
        truth_by_locus = dict(zip(
            df.loc[truth_mask, "LocusId"].tolist(),
            zip(ref.loc[truth_mask].to_numpy(np.float64).tolist(), (~variant.loc[truth_mask]).to_numpy(bool).tolist(),
                *(pd.to_numeric(df.loc[truth_mask, c], errors="coerce").to_numpy(np.float64).tolist()
                  for c in ("RepeatPurityShortAllele", "RepeatPurityLongAllele")))))
    df = df[primary & parseable & confident & variant]
    print("    truth catalog: %d loci -> %d on primary contigs with parseable counts inside the "
          "high-confidence regions and not skipped by EH for %s bp reads -> %d of them variant (%d variant loci "
          "kept for the join, including those EH skips)"
          % (n0, len(truth_locus_ids), eh_read_length, int((truth_mask & variant).sum()), len(df)))

    short = df[["LocusId", "NumRepeatsShortAllele", "RepeatPurityShortAllele"]].rename(
        columns={"NumRepeatsShortAllele": "true", "RepeatPurityShortAllele": "purity"})
    short["allele_rank"] = 0
    long_ = df[["LocusId", "NumRepeatsLongAllele", "RepeatPurityLongAllele"]].rename(
        columns={"NumRepeatsLongAllele": "true", "RepeatPurityLongAllele": "purity"})
    long_["allele_rank"] = 1
    out = pd.concat([short, long_], ignore_index=True)
    # ANALYSIS_OK[imputation]: malformed true/purity become NaN; label_and_filter drops NaN-true rows
    # as "missing_eh_or_true" downstream.
    for c in ("true", "purity"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out[["LocusId", "allele_rank", "true", "purity"]]
    return out, truth_locus_ids, truth_by_locus


# Locus-catalog agreement check (see ``_assert_catalog_agreement``): EH and the truth genotyped the
# same catalog, so nearly every truth locus should have a JSON record. A global-only tolerance would
# miss a gap concentrated in one allele-size range, eg. large-allele truth loci missing from the JSON while
# the global gap stays small.
_CATALOG_MISMATCH_GLOBAL_MAX = 0.02   # flag if >2% of the sample's truth loci have no JSON record
_CATALOG_MISMATCH_PERBIN_MAX = 0.15   # flag if any truth-allele-size bin is missing more than this
_CATALOG_SIZE_BIN_EDGES = (20, 50, 100, 200)  # truth repeat-count bin edges (open-ended below/above)
# extract_rows_and_join_truth turns kept rows into a DataFrame every this many rows.
_ROWS_PER_CHUNK = 200_000


def _size_bin_label(true_repeats):
    """Buckets a truth allele size (repeats) into one of the coarse ``_CATALOG_SIZE_BIN_EDGES`` bins."""
    edges = (0,) + _CATALOG_SIZE_BIN_EDGES + (float("inf"),)
    for lo, hi in zip(edges, edges[1:]):
        if lo <= true_repeats < hi:
            return ("%g+" % lo) if hi == float("inf") else ("%g-%g" % (lo, hi))
    return "?"


def _assert_catalog_agreement(json_locus_ids, truth_locus_ids, truth_df, source_desc):
    """Raises when too many of the sample's truth loci have no record in the EH JSON.

    One-directional on purpose: the JSON covers the whole catalog while the truth may omit loci it
    could not genotype, so loci found only in the JSON are expected and not counted.
    The gap is measured over ``truth_locus_ids`` (every truth locus, hom-ref included) overall, and
    within each truth-allele-size bucket over ``truth_df`` (the variant loci that are trained on,
    bucketed by their ``true`` allele sizes). Run it before the rows are joined so a silent catalog
    mismatch is reported at ingestion time instead of quietly dropping alleles downstream.
    """
    if not truth_locus_ids:
        return
    missing_loci = truth_locus_ids - json_locus_ids
    global_frac = len(missing_loci) / len(truth_locus_ids)

    # Bin only the variant loci that are truth loci: truth_df also holds loci left out of
    # truth_locus_ids (e.g. the ones EH skips for the read length), which would otherwise count toward
    # a bin's total but never as missing, diluting its gap.
    bins = {}
    in_truth = truth_df[truth_df["LocusId"].isin(truth_locus_ids)]
    for locus, true_val in in_truth.set_index("LocusId")["true"].items():
        if pd.isna(true_val):
            continue
        label = _size_bin_label(true_val)
        bins.setdefault(label, [0, 0])
        bins[label][1] += 1
        bins[label][0] += int(locus in missing_loci)
    worst_bin, worst_frac = None, 0.0
    for label, (missing, total) in bins.items():
        frac = missing / total if total else 0.0
        if frac > worst_frac:
            worst_bin, worst_frac = label, frac

    if global_frac > _CATALOG_MISMATCH_GLOBAL_MAX or worst_frac > _CATALOG_MISMATCH_PERBIN_MAX:
        raise RuntimeError(
            "%s: %d of the sample's %d truth loci (%.2f%%; limit %.2f%%) have no record in the EH "
            "JSON, worst truth-size bin '%s' at %.1f%% missing (limit %.1f%%). The JSON and the truth "
            "likely come from different catalogs -- re-download matching sources before proceeding. "
            "Example missing loci: %s" % (
                source_desc, len(missing_loci), len(truth_locus_ids), 100 * global_frac,
                100 * _CATALOG_MISMATCH_GLOBAL_MAX, worst_bin, 100 * worst_frac,
                100 * _CATALOG_MISMATCH_PERBIN_MAX, sorted(missing_loci)[:5]))
    print("  catalog agreement (%s): %.2f%% of truth loci missing from the JSON, worst bin '%s' %.1f%% missing"
          % (source_desc, 100 * global_frac, worst_bin, 100 * worst_frac), flush=True)


def _join_truth(json_df, tsv_df):
    """Left-joins truth onto the JSON rows by ``(locus_id, allele_rank)`` (keys asserted unique)."""
    assert not json_df.duplicated(["locus_id", "allele_rank"]).any(), \
        "JSON (locus_id, allele_rank) key is not unique"
    assert not tsv_df.duplicated(["LocusId", "allele_rank"]).any(), \
        "TSV (LocusId, allele_rank) key is not unique"
    return json_df.merge(tsv_df, how="left", left_on=["locus_id", "allele_rank"],
                         right_on=["LocusId", "allele_rank"], validate="one_to_one"
                         ).drop(columns=["LocusId"])


# Keeping loci where the sample's truth equals the reference (``keep_hom_ref_loci``). A hom-ref locus is kept with a probability set by its genotyping branch and the
# called size of its alleles (bins of QUOTA_SIZE_BINS_BP), so the rare large calls survive while the ~4M short
# fast-path calls per source are thinned. Measured on HG002 at 10x (v2.1 catalog), scored fast-path alleles per
# bin: 3.98M / 448k / 71k / 23k / 2.3k / 0 / 0 at hom-ref loci, and ~77k scored full-genotyper alleles there; these
# rates keep ~125k fast-path and all ~77k full-genotyper ones (parquet rows count both copies of a homozygous
# call, so about twice that; no-call loci are not kept). The branch's lowest rate is also the rate of the
# representative sample (``all_loci_representative``), so rates must not decrease with the bin.
HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN = {
    eh_json.BRANCH_QUICK: (0.02, 0.05, 0.15, 0.5, 1.0, 1.0, 1.0),
    eh_json.BRANCH_FULL: (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
}

# The hash that samples the hom-ref loci (``_locus_hash_fraction``), which ``extract_rows_and_join_truth`` records
# under HOM_REF_LOCI_SAMPLING_ATTR in the ``attrs`` of a table built with ``keep_hom_ref_loci`` (pandas writes them
# into the parquet's metadata). A parquet that records another hash, or none, holds other hom-ref loci than one built
# now, so an all-loci build rebuilds it and the all-loci assembly refuses it (``lacks_current_all_loci_sample``).
# ``assemble_branch`` records it in the all-loci branch parquets too, and ``assert_parquets_up_to_date`` refuses one
# that records another hash, or none.
HOM_REF_LOCI_SAMPLING_ATTR = "hom_ref_loci_sampling"
HOM_REF_LOCI_SAMPLING = "blake2b-48"


def _locus_hash_fraction(locus_id, individual):
    """A number in [0, 1) fixed for each (individual, LocusId) pair.

    Salting with the individual makes each person contribute different hom-ref loci (with the LocusId alone,
    every source and held-out sample kept the same ~2% of the catalog), while one person's coverages
    (HG002 at 10x, 20x and 31x) share each locus's number, and every run is reproducible. Their samples agree at
    every locus whose keep rate is the same at each coverage; the rate depends on the locus's genotyping branch and
    called sizes, which can differ between coverages, so a locus can be kept at one coverage and not at another.
    The number is 48 bits of a BLAKE2b digest of the whole key (exact in a float, so below 1), which makes different
    people's samples independent. A CRC would not: it is linear in the key's bits, so for names and LocusIds of equal
    lengths two people's values at a locus differ by the same XOR at every locus, and their samples overlap far more
    (or less) than by chance.
    ``HOM_REF_LOCI_SAMPLING`` names this hash, and must change whenever it does.
    """
    return int.from_bytes(hashlib.blake2b(("all-loci|%s|%s" % (individual, locus_id)).encode(),
                                          digest_size=6).digest(), "big") / 2.0 ** 48


def _hom_ref_keep_rate(branch, eh, motif_size):
    """The keep rate (``HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN``) of one called allele of ``branch``."""
    rates = HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN[branch]
    size_bin = bisect.bisect_right(QUOTA_SIZE_BINS_BP, eh * motif_size) - 1
    return rates[min(max(size_bin, 0), len(rates) - 1)]


def _locus_keep_and_representative_rates(locus_rows):
    """``(keep rate, representative rate)`` of one locus from its rows (see HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN).

    The keep rate is the highest rate among the locus's called alleles, so a locus with one rare large allele
    is kept like its rarest allele. The representative rate is the branch's lowest rate, the same for every
    locus of the branch. A locus with no called allele gets (0, 0): it has no features to train or score on,
    and eh_json labels a no-call with the full genotyper's branch whatever path it took, so it is left out of
    the all-loci sample whether or not it is a variant.
    """
    keep_rates, representative_rates = [], []
    for row in locus_rows:
        if row["eh"] is None or not row["motif_size"]:
            continue
        representative_rates.append(HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN[row["genotyping_branch"]][0])
        keep_rates.append(_hom_ref_keep_rate(row["genotyping_branch"], row["eh"], row["motif_size"]))
    return (max(keep_rates), min(representative_rates)) if keep_rates else (0.0, 0.0)


def _kept_rows_of_locus(locus_id, locus_rows, variant_truth_locus_ids, truth_by_locus, individual,
                        keep_all_hom_ref_loci=False):
    """The rows of one locus that ``extract_rows_and_join_truth`` keeps, with the all-loci columns added.

    Without ``truth_by_locus`` (the default extraction): the rows of a variant truth locus, unchanged. With it
    (the ``_load_truth_from_genotypes_tsv`` truth of every truth locus):
    also the rows of a hom-ref locus whose ``_locus_hash_fraction`` (for this
    ``individual``) falls below its keep rate (or every called hom-ref locus when ``keep_all_hom_ref_loci`` is
    True, e.g. for simulated-expansion matched controls), with ``true`` (the reference count) and ``purity``
    from ``truth_by_locus``. Every kept row then carries ``variant_locus``, ``truth_reference_repeats``, the
    locus's ``all_loci_keep_probability``, ``in_all_loci_pool`` (the locus would be kept at that rate whether
    or not it is a variant, so this subset favors neither) and ``all_loci_representative`` (kept at the
    branch's lowest rate, an equal-probability sample of all loci).
    """
    is_variant_locus = locus_id in variant_truth_locus_ids
    if truth_by_locus is None:
        return locus_rows if is_variant_locus else []
    entry = truth_by_locus.get(locus_id)
    if not is_variant_locus and not (entry is not None and entry[1]):
        return []
    keep_rate, representative_rate = _locus_keep_and_representative_rates(locus_rows)
    if keep_all_hom_ref_loci and keep_rate > 0.0:
        keep_rate, representative_rate = 1.0, 1.0
    hash_fraction = _locus_hash_fraction(locus_id, individual)
    if not is_variant_locus and hash_fraction >= keep_rate:
        return []
    # A variant locus that is not a truth locus (one EH skips for the read length) has no reference count.
    reference_repeats, _, short_purity, long_purity = entry if entry is not None else (np.nan, False, np.nan, np.nan)
    for row in locus_rows:
        row["variant_locus"] = is_variant_locus
        row["truth_reference_repeats"] = reference_repeats
        row["all_loci_keep_probability"] = keep_rate
        row["in_all_loci_pool"] = hash_fraction < keep_rate
        row["all_loci_representative"] = hash_fraction < representative_rate
        if not is_variant_locus:
            row["true"] = reference_repeats
            row["purity"] = long_purity if row["allele_rank"] else short_purity
    return locus_rows


def extract_rows_and_join_truth(json_paths, genotypes_tsv_path, high_confidence_bed_path, row_sample_id,
                                source_desc, keep_hom_ref_loci=False,
                                allow_sample_with_no_variant_truth_loci=False,
                                keep_all_hom_ref_loci=False):
    """Extracts the EH rows at the sample's variant truth loci and joins their truth.

    Shared by the training combos (``build_combo``) and the held-out samples
    (``heldout.build_sample``). A JSON on the 5.65M-locus catalog yields ~11M allele rows, most at loci
    that are hom-ref in this sample or absent from its truth, and every one of those
    would end up dropped (``label_and_filter`` and the accuracy-by-size report both need ``true``).
    Rows are therefore filtered while they are streamed out of ``eh_json.extract_rows`` (which reads
    one locus at a time) rather than after a DataFrame of all of them has been built, and the kept rows
    are turned into a DataFrame every ``_ROWS_PER_CHUNK`` rows so they are never all held as dicts.
    Peak memory is the kept rows plus the two ~5.5M-entry LocusId sets. A leading ``chr`` is stripped
    from the JSON's LocusIds to match ``_load_truth_from_genotypes_tsv``.

    ``source_desc`` (e.g. ``"HG002 31x"``) names the sample in the catalog-agreement check's message.
    Raises if no JSON row falls on a variant truth locus, which would mean the two disagree on LocusIds,
    or if too many truth loci have no JSON record (``_assert_catalog_agreement``). The table's ``attrs`` record
    ``EXTRACTION_VERSION``, which a parquet written from it keeps.

    With ``keep_hom_ref_loci``, a sample of the hom-ref truth loci is kept too, every row gets the
    all-loci columns (see ``_kept_rows_of_locus``), and the table's ``attrs`` name the hash that sampled them
    (``HOM_REF_LOCI_SAMPLING``), which a parquet written from it keeps. Rows are grouped by locus as
    they stream, so a locus is kept or dropped whole. With ``keep_all_hom_ref_loci`` (used for
    small targeted panels such as simulated-expansion matched controls), 100% of called hom-ref loci
    are kept rather than hash-thinned at 2%.

    ``allow_sample_with_no_variant_truth_loci`` turns a truth file with no variant locus at all from an error into
    whatever rows the sample does have (its kept hom-ref loci, or none). A whole-genome truth file lists millions of
    loci and a person is never hom-ref at all of them, so for those samples an empty variant truth means a broken
    truth file and the default keeps raising. It is for a sample whose truth covers a handful of loci, where being
    hom-ref at every one of them is ordinary (the simulated expansions' matched controls).
    """
    truth_df, truth_locus_ids, truth_map = _load_truth_from_genotypes_tsv(
        genotypes_tsv_path, high_confidence_bed_path, eh_json.typical_read_length_in_file(json_paths[0]),
        build_truth_by_locus=keep_hom_ref_loci)
    variant_truth_locus_ids = set(truth_df["LocusId"])
    if keep_hom_ref_loci and not row_sample_id:
        raise ValueError("%s: keep_hom_ref_loci needs row_sample_id, which names the individual the hom-ref loci "
                         "are sampled for" % source_desc)
    # One person's coverages (HG002_10x / _20x / _31x) get the same _locus_hash_fraction at each locus.
    individual = _COVERAGE_SUFFIX_RE.sub("", row_sample_id) if keep_hom_ref_loci else None
    variant_chunks, hom_ref_chunks, json_locus_ids = [], [], set()
    variant_rows, hom_ref_rows = [], []

    def _should_parse_locus(locus_result):
        lid = str(locus_result.get("LocusId") or "").removeprefix("chr")
        json_locus_ids.add(lid)
        if lid in variant_truth_locus_ids:
            return True
        if truth_map is None:
            return False
        entry = truth_map.get(lid)
        if entry is None or not entry[1]:
            return False
        if keep_all_hom_ref_loci:
            return True
        hf = _locus_hash_fraction(lid, individual)
        for v in (locus_result.get("Variants") or {}).values():
            if not v.get("QuickGenotype", False):
                return True
            gt = eh_json.parse_genotype(v.get("Genotype"))
            motif_size = len(v.get("RepeatUnit") or "")
            if gt and motif_size:
                for eh_val in gt:
                    if hf < _hom_ref_keep_rate(eh_json.BRANCH_QUICK, eh_val, motif_size):
                        return True
        return False

    def keep_locus(locus_id, locus_rows):
        kept = _kept_rows_of_locus(locus_id, locus_rows, variant_truth_locus_ids, truth_map, individual,
                                   keep_all_hom_ref_loci=keep_all_hom_ref_loci)
        (variant_rows if locus_id in variant_truth_locus_ids else hom_ref_rows).extend(kept)
        for rows, chunks in ((variant_rows, variant_chunks), (hom_ref_rows, hom_ref_chunks)):
            if len(rows) >= _ROWS_PER_CHUNK:
                chunks.append(pd.DataFrame(rows))
                rows.clear()

    for path in json_paths:
        locus_id, locus_rows = None, []
        for row in eh_json.extract_rows(path, sample_id=row_sample_id, locus_filter=_should_parse_locus):
            row_locus_id = str(row["locus_id"]).removeprefix("chr")
            if row_locus_id != locus_id:
                if locus_rows:
                    keep_locus(locus_id, locus_rows)
                locus_id, locus_rows = row_locus_id, []
            row["locus_id"] = row_locus_id
            locus_rows.append(row)
        if locus_rows:
            keep_locus(locus_id, locus_rows)
    for rows, chunks in ((variant_rows, variant_chunks), (hom_ref_rows, hom_ref_chunks)):
        if rows:
            chunks.append(pd.DataFrame(rows))
    if not variant_chunks and not (allow_sample_with_no_variant_truth_loci and not variant_truth_locus_ids):
        raise RuntimeError("%s: none of the %d JSON loci is one of the %d variant truth loci (example JSON "
                           "locus %s, example truth locus %s)"
                           % (source_desc, len(json_locus_ids), len(variant_truth_locus_ids),
                              next(iter(json_locus_ids), None), next(iter(variant_truth_locus_ids), None)))
    # The loci EH skips for the read length are already left out of truth_locus_ids. Measured on
    # HG03688's v2.1 output, that brings the gap from 0.65% overall and 66% in the largest truth-size
    # bin down to 0.02% overall and 0.1% in the worst bin, so a real catalog mismatch now stands out.
    _assert_catalog_agreement(json_locus_ids, truth_locus_ids, truth_df, source_desc)
    if not variant_chunks:
        # Nothing to join truth onto: every locus of this sample is hom-ref. The hom-ref rows already carry the
        # columns the join adds ("true", "purity"), so the table matches the other samples'.
        merged = pd.concat(hom_ref_chunks, ignore_index=True) if hom_ref_chunks else pd.DataFrame()
    else:
        merged = _join_truth(pd.concat(variant_chunks, ignore_index=True), truth_df)
        if hom_ref_chunks:
            merged = pd.concat([merged] + hom_ref_chunks, ignore_index=True)
    merged.attrs[EXTRACTION_VERSION_ATTR] = EXTRACTION_VERSION
    if keep_hom_ref_loci:
        merged.attrs[HOM_REF_LOCI_SAMPLING_ATTR] = HOM_REF_LOCI_SAMPLING
    return merged


def lacks_all_loci_columns(parquet_path, keep_hom_ref_loci):
    """True when an all-loci build (``keep_hom_ref_loci``) finds an existing parquet built without hom-ref loci.

    Such a parquet must be rebuilt rather than reused. The opposite case is fine: an all-loci parquet still
    holds every variant-locus row, and ``assemble_branch`` keeps only those for the variant-only recipe.
    """
    return keep_hom_ref_loci and os.path.exists(parquet_path) and not parquet_keeps_hom_ref_loci(parquet_path)


def lacks_current_all_loci_sample(parquet_path, keep_hom_ref_loci):
    """True when an all-loci build or assembly (``keep_hom_ref_loci``) finds an existing parquet without the hom-ref
    loci the current hash samples: one built without hom-ref loci (``lacks_all_loci_columns``), or with them sampled by
    a hash other than ``HOM_REF_LOCI_SAMPLING`` (what its metadata records; see ``extract_rows_and_join_truth``).

    The variant-locus rows do not depend on the hash, so a variant-only build or assembly still uses such a parquet.
    """
    return lacks_all_loci_columns(parquet_path, keep_hom_ref_loci) or (
        keep_hom_ref_loci and parquet_keeps_hom_ref_loci(parquet_path)
        and pd.read_parquet(parquet_path, columns=[]).attrs.get(HOM_REF_LOCI_SAMPLING_ATTR) != HOM_REF_LOCI_SAMPLING)


def parquet_keeps_hom_ref_loci(parquet_path):
    """True when ``parquet_path`` exists and was built with ``keep_hom_ref_loci`` (it has the all-loci columns)."""
    import pyarrow.parquet as pq  # local, as in parquet_contract_complaint
    return os.path.exists(parquet_path) and "variant_locus" in pq.ParquetFile(parquet_path).schema.names


def variant_locus_rows(df):
    """The rows the variant-only recipe uses: all of them for a parquet built without hom-ref loci, and only the
    variant-locus rows of one built with them (``keep_hom_ref_loci``), so today's training and reports come out
    the same from either kind of parquet."""
    return df[df["variant_locus"].to_numpy(bool)].reset_index(drop=True) if "variant_locus" in df.columns else df


def write_per_source_parquet(out_path, json_local, genotypes_tsv_local, high_confidence_bed_local, row_sample_id,
                             source_desc, keep_hom_ref_loci, sources, cloud_versions):
    """Extracts one source's rows, joins their truth and writes its per-source parquet to ``out_path``, then records
    what it was built from and deletes the downloads (``_record_sources_and_remove_downloads``).

    Shared by the training combos (``build_combo``), the held-out samples (``heldout.build_sample``) and the Hail Batch
    jobs of ``build_per_source_parquets_on_hail_batch.py``, so a parquet comes out the same wherever it is built.
    ``row_sample_id``, ``source_desc`` and ``keep_hom_ref_loci`` are passed to ``extract_rows_and_join_truth``;
    ``sources`` and ``cloud_versions`` to ``_record_sources_and_remove_downloads``.

    Returns:
        The rows written, as a DataFrame.
    """
    merged = extract_rows_and_join_truth(json_local, genotypes_tsv_local, high_confidence_bed_local, row_sample_id,
                                         source_desc, keep_hom_ref_loci=keep_hom_ref_loci).drop(columns=["sample_id"])
    # Feature columns stay float64 all the way to fit(). Downcasting here used to halve the parquet
    # and frame size, but it permanently quantized every value: sklearn's HistGradientBoosting upcasts
    # back to float64 internally (X_DTYPE) and bins to uint8, so the downcast bought nothing at fit
    # time while forcing the C++ scorer to reproduce it exactly. See features.build_matrix.
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    merged.to_parquet(out_path, index=False)
    _record_sources_and_remove_downloads(out_path, sources, cloud_versions)
    return merged


def build_per_source_parquet(out_path, sample, sample_label, row_sample_id, source_desc, json_dl_dir, truth_dl_dir,
                             force, keep_hom_ref_loci):
    """Downloads + joins one source and writes its per-source parquet, unless the one at ``out_path`` is reusable.

    Shared by ``build_combo`` and ``heldout.build_sample``. ``sample_label`` names the source's ``EH_RESULTS_ROOT``
    folder, ``sample`` its truth sample id; the JSON shards are downloaded into ``json_dl_dir`` and the truth TSV and
    BED into ``truth_dl_dir``. ``row_sample_id``, ``source_desc`` and ``keep_hom_ref_loci`` are passed to
    ``write_per_source_parquet``.

    Exits nonzero, before listing or downloading anything, when the parquet at ``out_path`` was built with the
    homopolymer hand-off fix (``built_with_homopolymer_handoff_fix``) or from another EH run's JSONs
    (``_eh_run_only_hail_batch_rebuilds``), which a build here would replace with a plain extraction of
    ``EH_RESULTS_ROOT``'s JSONs, naming the command that rebuilds it (``rebuild_command_for``).

    Returns:
        The written rows, or None when the cached parquet was reused.
    """
    if os.path.exists(out_path) and (built_with_homopolymer_handoff_fix(out_path)
                                     or _eh_run_only_hail_batch_rebuilds(out_path) not in (None, EH_RESULTS_ROOT)):
        sys.exit("ERROR: %s was built with the homopolymer hand-off fix or from another EH run's JSONs, which a build "
                 "here would replace with a plain extraction of %s's JSONs; rebuild it with %s"
                 % (out_path, EH_RESULTS_ROOT, rebuild_command_for(out_path)))
    json_remote = _list_json_inputs(sample_label)
    truth_sources = _truth_sources(sample, truth_dl_dir)
    sources = [("json shard %d" % i, r, os.path.join(json_dl_dir, os.path.basename(r)))
               for i, r in enumerate(json_remote)] + truth_sources
    # Checked even when the parquet cache below is about to be reused -- an --force-free run must
    # still detect that the inputs it would otherwise silently keep trusting have moved on. Deletes any
    # locally-stale (bucket-newer / content-changed) copy so _download re-fetches it below.
    _check_freshness(source_desc, sources)
    if _parquet_reusable(out_path, sources, force or lacks_current_all_loci_sample(out_path, keep_hom_ref_loci)):
        return None

    print("    %s: %d JSON file(s) + 1 truth TSV + 1 high-confidence BED" % (source_desc, len(json_remote)), flush=True)
    cloud_versions = _cloud_versions(sources)
    json_local = _download(json_remote, json_dl_dir)
    genotypes_tsv_local, high_confidence_bed_local = _download([r for _, r, _ in truth_sources], truth_dl_dir)
    # _check_freshness could only judge shards that already existed locally. Anything just fetched
    # (a first download, or a refreshed object) is judged here, before it is parsed into features.
    assert_eh_build_matches(source_desc, [("json shard %d" % i, p) for i, p in enumerate(json_local)])
    return write_per_source_parquet(out_path, json_local, genotypes_tsv_local, high_confidence_bed_local,
                                    row_sample_id, source_desc, keep_hom_ref_loci, sources, cloud_versions)


def build_combo(subdir, sample, cov_label, sample_label, data_dir, force, keep_hom_ref_loci=False):
    """Downloads + joins one combo and writes its per-combo parquet (all rows, both branches).

    ``sample_label`` names the combo's ``EH_RESULTS_ROOT`` folder (see ``COMBOS``). ``keep_hom_ref_loci`` is
    passed to ``extract_rows_and_join_truth``.
    """
    out_path = os.path.join(data_dir, subdir, "%s_%s.parquet" % (sample, cov_label))
    print("=== %s %s -> %s ===" % (sample, cov_label, out_path))

    # Sample-level (not sample+coverage-level) dir for the truth TSV and BED, which don't depend on
    # coverage. _record_sources_and_remove_downloads deletes them after each build, so each of HG002's
    # 3 coverages downloads them again (~150MB), the price of not keeping every sample's downloads.
    merged = build_per_source_parquet(out_path, sample, sample_label, "%s_%s" % (sample, cov_label),
                                      "%s %s" % (sample, cov_label),
                                      os.path.join(data_dir, subdir, "_downloads", "%s_%s" % (sample, cov_label)),
                                      os.path.join(data_dir, subdir, "_downloads", sample), force, keep_hom_ref_loci)
    if merged is None:
        n = len(pd.read_parquet(out_path, columns=["eh"]))
        print("    parquet up-to-date; skipping (to rebuild: --build-only --force, then "
              "check_truth_genotypes_against_short_reads.py --mark, then assemble)  [%d rows]" % n)
        return n
    matched = int(merged["true"].notna().sum())
    print("    %d rows, %d matched truth (%.4f), %d quick / %d full"
          % (len(merged), matched, matched / max(len(merged), 1),
             int((merged["genotyping_branch"] == "quick").sum()),
             int((merged["genotyping_branch"] == "full").sum())))
    return len(merged)


def _chrom_from_locus(locus_id):
    """Returns the normalized chromosome ({1..22,X,Y}) from a ``locus_id`` like ``1-5917-..``."""
    chrom = locus_id.astype(str).str.split("-").str[0].str.replace(r"^chr", "", regex=True)
    return chrom.where(chrom.isin(VALID_CHROMS))


# Written into the per-source parquets by check_truth_genotypes_against_short_reads.py --mark: True on every row of a
# locus where the person's own short reads clearly contradict the truth genotype (at loci where EH disagrees with it).
TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN = "truth_contradicted_by_short_reads"


def parquets_without_the_short_read_truth_check(paths):
    """Returns the parquets in ``paths`` that lack ``TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN``."""
    import pyarrow.parquet as pq  # local: only the parquet-facing callers need this dependency
    return [p for p in paths if TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN not in pq.ParquetFile(p).schema_arrow.names]


def assert_parquets_were_checked_against_short_reads(paths, accepted_judging_rules=()):
    """Raises if any parquet in ``paths`` lacks ``TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN``, or was marked with a
    judging rule other than the current one or ``accepted_judging_rules`` (fingerprints of earlier rules whose marks
    are kept on purpose, e.g. to train on the same labels as an earlier model), naming them and the commands that
    mark them. A parquet whose column
    carries no marking record (a spiked sample's, set to False when its table is written) is not checked for its rule.

    Raises:
        RuntimeError: if a parquet was never marked by ``check_truth_genotypes_against_short_reads.py --mark`` (or was
            rebuilt since), or was marked with an earlier judging rule.
    """
    import check_truth_genotypes_against_short_reads as truth_check  # local: it imports this module
    unmarked = sorted(parquets_without_the_short_read_truth_check(paths))
    rule = truth_check.judging_rule_fingerprint()
    accepted = {rule, *accepted_judging_rules}
    stale = sorted(p for p in paths
                   if (truth_check.parquet_check_record(p) or {}).get("judging_rule", rule) not in accepted)
    if unmarked or stale:
        # The marking command names the folders of the first such parquet: a held-out sample's (real_43/) or a
        # training data folder's (whose promoted-sample links name its held-out folder).
        first = (unmarked or stale)[0]
        folder = os.path.dirname(os.path.dirname(first))
        if os.path.basename(os.path.dirname(first)) == "real_43":
            command = check_truth_genotypes_against_short_reads_command("<its training data folder>", folder)
        else:
            command = check_truth_genotypes_against_short_reads_command(folder, heldout_data_dir_of(folder))
        # A folder built with the homopolymer hand-off fix is assembled by its builder, which has the same option (a
        # dataset.py run would replace its parquets with plain e90307c tables).
        keep_every_truth_label = ("keep every truth label (%s --keep-truth-labels-contradicted-by-short-reads; "
                                  "for heldout.py, leave out --drop-truth-labels-contradicted-by-short-reads)"
                                  % ("build_per_source_parquets_with_homopolymer_handoff_fix.py"
                                     if built_with_homopolymer_handoff_fix(first) else "dataset.py"))
        # A folder with spiked samples is assembled by simulated_expansions/add_to_training_tables.py (dataset.py
        # refuses it), which always leaves out the contradicted labels but can accept an earlier judging rule's marks.
        spiked = holds_spiked_samples(folder)
        if stale and not unmarked:
            raise RuntimeError(
                "%d per-source parquet(s) were marked with a judging rule other than the current one (%s): %s. Mark "
                "them again with `%s`, or %s."
                % (len(stale), rule, ", ".join(stale[:5]) + (" ..." if len(stale) > 5 else ""), command,
                   "keep their marks (simulated_expansions/add_to_training_tables.py%s)"
                   % "".join(" --accept-judging-rule %s" % r for r in sorted(
                       {truth_check.parquet_check_record(p)["judging_rule"] for p in stale}))
                   if spiked else keep_every_truth_label))
        raise RuntimeError(
            "%d per-source parquet(s) lack the %s column (never marked, or rebuilt since): %s. Mark them with "
            "`%s` (first launch the measuring jobs without --mark if it reports people as not measured)%s."
            % (len(unmarked), TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN,
               ", ".join(unmarked[:5]) + (" ..." if len(unmarked) > 5 else ""), command,
               "" if spiked else ", or " + keep_every_truth_label))


def _relabel_hom_calls_from_dropped_twins(df, valid_before_own_filter, no_own_metrics, eh, true, motif,
                                          keep_hom_twin_true=False):
    """Updates ``true`` (and ``purity``, when present) on each kept diploid homozygous row using its dropped ``rank=1`` twin.

    ExpansionHunter emits a single ``AlleleQualityMetrics`` entry for a homozygous diploid call
    (``has_own_quality_metrics=True`` on ``allele_rank=0``, ``False`` on ``allele_rank=1``).
    Historically, dropping ``allele_rank=1`` before labeling compared the single emitted entry only
    to the shorter truth allele, hiding missed heterozygous expansions (e.g. a ``10/10`` call on
    true ``10/50`` was labeled ``OK`` with ``t=0``).

    Before dropping the ``no_own_metrics`` twin, this pairs each valid kept row with its valid
    dropped twin at the same locus (same ``[individual?, sample_id?, locus_id]`` and equal ``eh``):
      - If both truth alleles pass tolerance: keep ``rank=0``'s ``true`` (``OK``).
      - If exactly one truth allele fails tolerance: target the failing allele.
      - If both truth alleles fail tolerance: target whichever has the larger ``|log(eh / true)|``
        (tie-breaking toward ``rank=1`` so missed expansions are preferred over contractions).

    Updating ``true`` before ``features.add_labels`` means both the direction head
    (``pOk``/``pTooShort``/``pTooLong``) and the length head (``t = log(eh) - log(true)`` ->
    ``PredictedLengthCorrectionFactor``) reflect the homozygous genotype call as a whole.
    When ``keep_hom_twin_true`` is True, also records the other truth allele of each paired diploid
    homozygous call in ``hom_twin_true`` (NaN elsewhere) so held-out evaluation can report true
    2-allele diploid MAE alongside 1-row MAE.
    """
    if keep_hom_twin_true:
        df["hom_twin_true"] = np.nan
    twin_mask = valid_before_own_filter & no_own_metrics
    if not twin_mask.any():
        return
    kept_mask = valid_before_own_filter & ~no_own_metrics
    if not kept_mask.any():
        return

    key_cols = [c for c in ("individual", "sample_id") if c in df.columns] + ["locus_id"]

    r1 = df.loc[twin_mask, key_cols].copy()
    r1["_eh1"] = eh.loc[twin_mask].to_numpy(dtype=float)
    r1["_true1"] = true.loc[twin_mask].to_numpy(dtype=float)
    has_purity = "purity" in df.columns
    if has_purity:
        r1["_purity1"] = df.loc[twin_mask, "purity"].to_numpy()
    # Guard against any duplicate locus keys (e.g. multi-variant locus) by keeping the first twin.
    r1 = r1.drop_duplicates(subset=key_cols, keep="first")

    r0 = df.loc[kept_mask, key_cols].copy()
    r0["_orig_idx"] = df.index[kept_mask]
    r0["_eh0"] = eh.loc[kept_mask].to_numpy(dtype=float)
    r0["_true0"] = true.loc[kept_mask].to_numpy(dtype=float)
    r0["_motif0"] = motif.loc[kept_mask].to_numpy(dtype=float)

    paired = r0.merge(r1, on=key_cols, how="inner")
    if paired.empty:
        return

    # Only pair rows with matching called allele size (same homozygous call).
    eh0 = paired["_eh0"].to_numpy(dtype=float)
    eh1 = paired["_eh1"].to_numpy(dtype=float)
    same_call = np.isclose(eh0, eh1, rtol=0.0, atol=1e-9)
    if not same_call.any():
        return
    paired = paired[same_call]
    eh0 = eh0[same_call]
    t0 = paired["_true0"].to_numpy(dtype=float)
    t1 = paired["_true1"].to_numpy(dtype=float)
    m0 = paired["_motif0"].to_numpy(dtype=float)

    d0 = features.direction_codes_against_truth(eh0, t0, m0)
    d1 = features.direction_codes_against_truth(eh0, t1, m0)
    err0 = np.abs(np.log(eh0) - np.log(t0))
    err1 = np.abs(np.log(eh0) - np.log(t1))

    use_r1 = ((d0 == features.OK) & (d1 != features.OK)) | (
        (d0 != features.OK) & (d1 != features.OK) & (err1 >= err0 - 1e-12)
    )
    if keep_hom_twin_true:
        # Record the non-selected truth allele so {true, hom_twin_true} is the exact diploid truth pair.
        df.loc[paired["_orig_idx"].to_numpy(), "hom_twin_true"] = np.where(use_r1, t0, t1)
    if use_r1.any():
        target_idx = paired["_orig_idx"].to_numpy()[use_r1]
        df.loc[target_idx, "true"] = t1[use_r1]
        # Keep each truth allele's purity with its repeat count.
        if has_purity:
            df.loc[target_idx, "purity"] = paired["_purity1"].to_numpy()[use_r1]


def row_eligibility(df):
    """Returns ``label_and_filter``'s row-eligibility checks, computed from its narrow input columns only.

    Shared by ``label_and_filter`` and the capped held-out sampler (``heldout._load_sampled_for_eval``), which
    picks its rows from these columns before reading any feature column, so both select the same population.

    Args:
        df: Rows with ``chrom`` (``_chrom_from_locus``), ``eh``, ``true``, ``motif_size`` and, when the parquet has
            it, ``has_own_quality_metrics``.

    Returns:
        ``(eh, true, motif, valid, drops, no_own_metrics)``: the numeric ``eh`` / ``true`` / ``motif_size`` Series;
        the rows that pass every check before the quality-metrics ownership filter; ``{drop reason: rows}`` of
        those checks (applied in order, each counting only the rows still kept); and the rows ExpansionHunter
        gives no quality metrics of their own.
    """
    # ANALYSIS_OK[imputation]: NaN eh/true/motif drive the missing_eh_or_true/missing_motif_size drops below.
    eh = pd.to_numeric(df["eh"], errors="coerce")
    true = pd.to_numeric(df["true"], errors="coerce")
    motif = pd.to_numeric(df["motif_size"], errors="coerce")

    # ExpansionHunter scores the model once per AlleleQualityMetrics entry, and emits only ONE entry
    # for a homozygous or hemizygous call. The extractor still yields one row per genotype copy (the
    # accuracy-by-size report's truth join needs two rows per locus). Before dropping the rank-1 twin,
    # label_and_filter folds its truth allele into rank-0's target so missed heterozygous alleles (e.g. 10/10
    # on true 10/50) are labeled TOO_SHORT with t = log(10/50) rather than OK. Parquets built before this
    # column existed have no such marker, so they are left alone rather than silently half-filtered --
    # the freshness guards catch those separately.
    # ANALYSIS_OK[imputation]: eh_json always writes a bool here, so a NaN can only come from concatenating
    # a parquet that lacks the column; such rows are kept, matching the whole-column fallback below.
    no_own_metrics = (~df["has_own_quality_metrics"].fillna(True).astype(bool)
                      if "has_own_quality_metrics" in df.columns
                      else pd.Series(False, index=df.index))

    valid = pd.Series(True, index=df.index)
    drops = {}
    for name, bad in (("chrM_or_unknown_contig", df["chrom"].isna()),
                      ("missing_eh_or_true", eh.isna() | true.isna()),
                      ("nonpositive_eh_or_true", (eh <= 0) | (true <= 0)),
                      ("missing_motif_size", motif.isna() | (motif <= 0))):
        bad = bad & valid
        drops[name] = int(bad.sum())
        valid &= ~bad
    return eh, true, motif, valid, drops, no_own_metrics


def label_and_filter(df, drop_truth_contradicted_by_short_reads=False, keep_hom_twin_true=False):
    """Adds ``chrom`` + the q/direction labels and drops unusable rows.

    Drops chrM/unknown contigs, missing/non-positive ``eh``/``true``, missing
    motif, and alleles ExpansionHunter never scores (``has_own_quality_metrics`` False -- the second
    genotype copy of a homozygous call), then derives the labels + genotyping-regime routing via
    ``features.add_labels``. Before dropping a homozygous call's ``has_own_quality_metrics=False``
    twin, its truth allele is folded into the kept ``rank=0`` row (``_relabel_hom_calls_from_dropped_twins``)
    so a homozygous call's single emitted ``AlleleQualityMetrics`` entry is labeled by the worst/failing
    truth allele of the diploid genotype (both direction and ``t = log(eh) - log(true)``).
    Shared by the training-pool assembly and the held-out-sample benchmark so both apply identical
    filtering. Does NOT filter on truth repeat purity -- impure loci are kept in both training and
    eval (purity is available to the report's opt-in stratification pill via ``accuracy_by_size.py``
    instead of being used as a blanket exclusion).

    With ``drop_truth_contradicted_by_short_reads``, also drops the rows marked in
    ``TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN`` (loci whose truth genotype the person's own short reads contradict);
    a frame without that column loses nothing, so callers that require the check verify the column first
    (``parquets_without_the_short_read_truth_check``).

    Returns:
        A ``(kept_df, drop_counts)`` tuple. ``kept_df`` has ``chrom`` + the label columns added and
        the ``is_negative_locus`` column (always False) of a parquet that records no ``EXTRACTION_VERSION`` dropped.
        ``locus_id`` stays, so the assembled branch tables can be joined per locus.
    """
    df = df.copy()
    df["chrom"] = _chrom_from_locus(df["locus_id"])
    eh, true, motif, keep, drops, no_own_metrics = row_eligibility(df)

    truth_contradicted = (df[TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN].to_numpy(bool)
                          if drop_truth_contradicted_by_short_reads and TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN in df.columns
                          else np.zeros(len(df), bool))

    # Fold homozygous rank-1 truth into rank-0 before dropping no_own_metrics (excluding short-read-contradicted loci).
    valid_for_pairing = keep & ~pd.Series(truth_contradicted, index=df.index)
    _relabel_hom_calls_from_dropped_twins(df, valid_for_pairing, no_own_metrics, eh, true, motif,
                                          keep_hom_twin_true=keep_hom_twin_true)

    for name, bad in (("no_own_quality_metrics", no_own_metrics),
                      ("truth_contradicted_by_short_reads", pd.Series(truth_contradicted, index=df.index))):
        bad = bad & keep
        drops[name] = int(bad.sum())
        keep &= ~bad

    df = df[keep].reset_index(drop=True)
    features.add_labels(df)
    df = df.drop(columns="is_negative_locus", errors="ignore")
    return df, drops


def _assert_parts_share_feature_contract(parts):
    """Raises if any per-combo parquet no longer matches the current extractor/feature contract.

    ``assemble_branch`` concatenates these parts, and ``pd.concat`` silently fills a column that
    only some parts carry with NaN -- so a part built before a ``features.py`` feature addition
    would contribute all-NaN values for the new feature instead of failing. Checking up front turns
    that into an actionable error naming the stale parquets.

    Uses the same ``parquet_contract_complaint`` as ``_parquet_reusable`` and the eval path, so all
    three agree on what "off-contract" means: a missing feature column, a missing
    ``has_own_quality_metrics``, float32 feature storage, or another ``EXTRACTION_VERSION``. The rebuild command is
    chosen per path, since ``dataset.py`` and ``heldout.py`` each write only their own tree, and named once per
    complaint and command (``rebuild_instructions_by_complaint``).
    """
    stale = {p: c for p, c in ((p, parquet_contract_complaint(p)) for p in parts) if c}
    if stale:
        raise RuntimeError(
            "%d per-combo parquet(s) no longer match the current feature contract and would "
            "contribute all-NaN, quantized or differently extracted rows if concatenated:%s"
            % (len(stale), rebuild_instructions_by_complaint(stale)))


# Called allele size bins (bp) for the training-row quotas.
QUOTA_SIZE_BINS_BP = [0, 20, 40, 60, 100, 150, 300, np.inf]


def quota_sample(motif_size, eh, idx, cap, seed, by_motif_size_category=False):
    """Seeded subsample of ``idx`` down to ``cap`` rows, spread evenly over quota cells.

    A cell is (homopolymer or not) x (called allele size in bp, ``QUOTA_SIZE_BINS_BP``), or with
    ``by_motif_size_category`` (motif-size category, ``features.MOTIF_SIZE_CATEGORY_LABELS``) x (called
    size bin). Every cell gets the same quota, and a cell smaller than the quota keeps all its rows, with
    the unused share going to the other cells. Without this, a uniform subsample is ~60% homopolymers and
    leaves few large non-homopolymer alleles. With only two motif groups, a growth of large homopolymer
    calls takes quota from every non-homopolymer size bin; with the nine categories, each motif size gets
    its own quota. The assembled branch tables were capped per source with a top-up by these same
    nine-category cells (``_cap_rows_per_genotyping_regime``), so a rare category keeps its rows up to each
    source's per-regime quota. The cells are built from features (motif size and the CALLED size),
    never from the truth, so the conditional distribution of the targets given the features is
    unchanged; only how many examples each region of feature space gets moves. That makes a quota
    sample fine for TRAINING rows but not for rows that estimate frequencies (early stopping,
    calibration, evaluation), which must stay representative (see ``_cap_rows_per_genotyping_regime``).

    Args:
        motif_size: Per-row motif size for the whole frame.
        eh: Per-row called allele size (repeat units) for the whole frame.
        idx: Row indices to sample from.
        cap: Number of rows to keep (None or 0 = keep all).
        seed: RNG seed.
        by_motif_size_category: Use the nine motif-size categories instead of homopolymer or not.
    """
    if not cap or idx.size <= cap:
        return idx
    cell, cells, counts, level = _quota_cells_and_level(motif_size, eh, idx, cap, by_motif_size_category)
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(idx[cell == c], min(n, level), replace=False)
                                   for c, n in zip(cells, counts)]))


def quota_cells(motif_size, eh, idx, by_motif_size_category=False):
    """Returns the quota cell (homopolymer or not, or with ``by_motif_size_category`` the motif-size category,
    x called size bin) of each row in ``idx``."""
    called_bp = eh[idx] * motif_size[idx]
    motif_group = (features.motif_size_category(motif_size[idx]) if by_motif_size_category
                   else (motif_size[idx] == 1).astype(int))
    return motif_group * len(QUOTA_SIZE_BINS_BP) + np.digitize(called_bp, QUOTA_SIZE_BINS_BP)


def _quota_cells_and_level(motif_size, eh, idx, cap, by_motif_size_category=False):
    """Returns ``(per-row cell of idx, cells, cell counts, per-cell quota)`` for a cap of ``cap`` rows."""
    cell = quota_cells(motif_size, eh, idx, by_motif_size_category)
    cells, counts = np.unique(cell, return_counts=True)
    # Largest per-cell quota whose total stays within cap.
    lo, hi = 0, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(counts, mid).sum() <= cap:
            lo = mid
        else:
            hi = mid - 1
    return cell, cells, counts, lo


def _quota_top_up(motif_size, eh, idx, chosen, cap, seed, by_motif_size_category=True):
    """Returns extra rows of ``idx`` (not in ``chosen``) that bring each quota cell up to its quota.

    The quota is ``quota_sample``'s for ``cap`` rows of ``idx`` (by default across all nine motif-size
    categories so rare motif categories are not starved before ``train.py --quota-by-motif-size-category``
    sees them); rows already in ``chosen`` count toward it, so only cells ``chosen`` under-fills (the rare
    ones) get extra rows. ``cap`` is positive and smaller than ``idx.size``: a pool within the cap has no quota to
    fill (``_cap_rows_per_genotyping_regime`` keeps it whole).
    """
    cell, cells, counts, level = _quota_cells_and_level(
        motif_size, eh, idx, cap, by_motif_size_category=by_motif_size_category)
    already = np.isin(idx, chosen)
    rng = np.random.default_rng(seed)
    extra = []
    for c, n in zip(cells, counts):
        in_cell = cell == c
        need = min(n, level) - int((in_cell & already).sum())
        if need > 0:
            extra.append(rng.choice(idx[in_cell & ~already], need, replace=False))
    return np.sort(np.concatenate(extra)) if extra else idx[:0]


def _cap_all_loci_rows_per_genotyping_regime(df, cap, seed):
    """The all-loci counterpart of ``_cap_rows_per_genotyping_regime``, for parquets built with ``keep_hom_ref_loci``.

    Per regime, the representative rows are the ``all_loci_representative`` ones (an equal-probability sample of
    all loci; a seeded uniform sample of ``cap`` of them when there are more), and the training-only quota
    top-up comes from the ``in_all_loci_pool`` rows, which favor neither variant nor hom-ref loci. Variant-locus
    rows outside the pool are left out, so no step of the all-loci recipe draws more from variant loci. They stay
    in the per-source parquets, and today's sample of them in the ``variant_loci`` population's parquets, so the
    length head can take its rows from those (``train.py --length-head-training-population variant_loci``) without a
    new extraction. Without that option, ``train.py --training-population all_loci`` fits the length head on the
    rows of this parquet where the out-of-fold gate fires, as the variant-loci recipe does on its own population.
    """
    return _cap_rows_per_genotyping_regime(df, cap, seed, df["in_all_loci_pool"].to_numpy(bool),
                                           df["all_loci_representative"].to_numpy(bool))


def _cap_rows_per_genotyping_regime(df, cap, seed, in_pool=None, is_representative=None):
    """Caps each ``genotyping_regime`` at ``cap`` representative rows plus a training-only quota top-up.

    Keeps a seeded uniform sample of at most ``cap`` rows per regime, marked ``representative`` True:
    early stopping, isotonic calibration and the report's CV test rows draw only from these, so the
    frequencies they estimate match what ExpansionHunter scores. It then adds the rows ``quota_sample``
    would have kept with its motif-size-category cells (nine motif-size categories x called size bin) that
    the uniform sample missed (``_quota_top_up``, preserving rare motif categories and large alleles),
    marked ``representative`` False, which only ever join training rows.

    ``in_pool`` and ``is_representative`` (boolean arrays, default all True) restrict the top-up and the uniform
    sample to those rows (see ``_cap_all_loci_rows_per_genotyping_regime``).
    """
    motif, eh = df["motif_size"].to_numpy(float), df["eh"].to_numpy(float)
    in_pool = np.ones(len(df), bool) if in_pool is None else in_pool
    is_representative = np.ones(len(df), bool) if is_representative is None else is_representative
    kept, representative = [], []
    for regime in sorted(df["genotyping_regime"].unique()):
        in_regime = (df["genotyping_regime"] == regime).to_numpy()
        pool, uniform = np.where(in_regime & in_pool)[0], np.where(in_regime & is_representative)[0]
        if uniform.size > cap:
            uniform = np.sort(np.random.default_rng(seed).choice(uniform, cap, replace=False))
        # A pool within the cap is kept whole, as quota_sample would keep it.
        extra = (np.setdiff1d(pool, uniform) if pool.size <= cap
                 else _quota_top_up(motif, eh, pool, uniform, cap, seed + 1))
        kept += [uniform, extra]
        representative += [np.ones(uniform.size, bool), np.zeros(extra.size, bool)]
    if not kept:
        return df.assign(representative=True)
    rows = np.concatenate(kept)
    order = np.argsort(rows, kind="stable")
    return df.iloc[rows[order]].assign(representative=np.concatenate(representative)[order]).reset_index(drop=True)


_COVERAGE_SUFFIX_RE = re.compile(r"_\d+x$")
# The spiked samples of simulated_expansions/spike_in_expansions.py are named <person>_spiked_<k>: a real person's reads
# with simulated expanded alleles added, so never a person to hold out (train._calibration_people).
_SPIKED_SAMPLE_RE = re.compile(r"_spiked_\d+$")


def is_spiked_sample(individual):
    """True for a spiked sample (simulated expansions added to a real person's reads, ``_SPIKED_SAMPLE_RE``)."""
    return bool(_SPIKED_SAMPLE_RE.search(str(individual)))


def person_of_sample(individual):
    """The real person whose reads a sample holds: a spiked sample's person, else the sample itself."""
    return _SPIKED_SAMPLE_RE.sub("", str(individual))


# The summary build_per_source_parquets_with_homopolymer_handoff_fix.py writes next to each per-source parquet it builds.
HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX = ".homopolymer_handoff_fix.json"


def built_with_homopolymer_handoff_fix(parquet_path):
    """True when the per-source parquet ``parquet_path`` (after resolving symlinks) was built by
    build_per_source_parquets_with_homopolymer_handoff_fix.py: its ``HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX`` summary is
    next to it, or its record of sources names the fix (a folder copied without the summaries keeps only the record)."""
    real_path = os.path.realpath(parquet_path)
    if os.path.exists(real_path + HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX):
        return True
    if not os.path.exists(_sources_record_path(real_path)):
        return False
    with open(_sources_record_path(real_path)) as f:
        return "homopolymer_handoff_fix" in json.load(f)


def holds_spiked_samples(data_dir):
    """True when ``data_dir/real_quick/`` holds spiked samples' parquets, i.e. it was built by
    ``simulated_expansions/add_to_training_tables.py`` from links to another data folder's per-source parquets, which
    a rebuild here would overwrite through the links."""
    return any(is_spiked_sample(os.path.basename(path)[:-len(".parquet")])
               for path in glob.glob(os.path.join(data_dir, SOURCE_SUBDIR, "*.parquet")))


def individual_of_part(path):
    """Returns the person a per-combo parquet comes from: its basename minus any ``_<N>x`` coverage suffix.

    ``HG002_10x`` / ``HG002_20x`` / ``HG002_31x`` are the same person at three coverages, so a split that
    holds out whole people (``train._calib_mask``) must group them.
    """
    return _COVERAGE_SUFFIX_RE.sub("", os.path.splitext(os.path.basename(path))[0])


# Where assemble_branch writes each training population's branch parquets (data/<subdir>/<branch>.parquet).
# "variant_loci" is today's recipe; "all_loci" needs per-source parquets built with --keep-hom-ref-loci.
BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION = {"variant_loci": "parquet", "all_loci": "parquet_all_loci"}

# The attrs key under which assemble_branch records the fingerprint of the per-source parquets a branch parquet is
# assembled from (``_source_parquets_fingerprint``), which assert_parquets_up_to_date compares with theirs now.
SOURCE_PARQUETS_ATTR = "source_parquets_fingerprint"


def _source_parquets_fingerprint(paths):
    """Returns the sha256 of the names of the per-source parquets ``paths`` and of the files the links among them
    resolve to.

    Removing a per-source parquet, or linking one to another file, changes it, though neither leaves a remaining file
    newer than the branch parquet. A file that is not a link counts by its name only, so moving the data folder keeps
    the fingerprint.
    """
    return hashlib.sha256(json.dumps(sorted(
        [os.path.basename(p), os.path.realpath(p) if os.path.islink(p) else ""] for p in paths)).encode()).hexdigest()


def assemble_branch(data_dir, branch, subdir, training_population="variant_loci",
                    drop_truth_contradicted_by_short_reads=True, accepted_judging_rules=()):
    """Assembles one branch's per-combo parquets, labels + filters, writes data/<population subdir>/<branch>.

    ``accepted_judging_rules``: earlier truth-check judging rules whose marks are accepted
    (``assert_parquets_were_checked_against_short_reads``).

    With ``drop_truth_contradicted_by_short_reads`` (the default), the rows whose truth genotype the person's own short
    reads contradict are left out (``label_and_filter``), and every part must have been marked by
    ``check_truth_genotypes_against_short_reads.py --mark``; a part without the column raises instead of silently
    training on those labels.

    Parts are read, filtered and labeled one at a time, and each keeps a uniform sample of at most
    ``MAX_ALLELES_PER_SOURCE_PER_GENOTYPING_REGIME`` representative rows per genotyping regime plus a
    training-only quota top-up of rare cells (``_cap_rows_per_genotyping_regime``): on the 5.65M-locus
    v2.1 catalog one source has ~1.5M allele rows (~590MB in memory), so concatenating all 54 sources
    whole would need ~32GB. The rare regimes stay whole because they rarely reach the cap.

    ``training_population`` "variant_loci" uses only the variant-locus rows (today's recipe, the same from
    either kind of parquet) and writes ``data/parquet/``; "all_loci" uses the all-loci sample
    (``_cap_all_loci_rows_per_genotyping_regime``) and writes ``data/parquet_all_loci/``
    (``BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION``).
    """
    parts = sorted(glob.glob(os.path.join(data_dir, subdir, "*.parquet")))
    if not parts:
        print("\n%s branch: no per-combo parquets in %s/ -- skipping" % (branch, subdir))
        return
    _assert_parts_share_feature_contract(parts)
    if drop_truth_contradicted_by_short_reads:
        assert_parquets_were_checked_against_short_reads(parts, accepted_judging_rules)
    if training_population == "all_loci":
        without_all_loci_sample = [p for p in parts if lacks_current_all_loci_sample(p, keep_hom_ref_loci=True)]
        if without_all_loci_sample:
            raise RuntimeError("%d per-source parquet(s) were built without hom-ref loci, or with them sampled by "
                               "another hash than %s, so the all-loci population cannot be assembled; rebuild them, "
                               "then assemble it again: %s"
                               % (len(without_all_loci_sample), HOM_REF_LOCI_SAMPLING,
                                  rebuild_commands_by_builder(without_all_loci_sample, keep_hom_ref_loci=True)))
    import pyarrow.parquet as pq
    cap_rows = (_cap_all_loci_rows_per_genotyping_regime if training_population == "all_loci"
                else _cap_rows_per_genotyping_regime)
    kept_parts, drops, n0 = [], {}, 0
    for part in parts:
        # Push branch (and variant_locus for variant_loci recipe) down into PyArrow so only needed
        # rows are decoded into pandas (huge win for full branch, ~5% of rows per parquet).
        schema_names = set(pq.ParquetFile(part).schema_arrow.names)
        row_filters = [("genotyping_branch", "=", branch)]
        if training_population == "variant_loci" and "variant_locus" in schema_names:
            row_filters.append(("variant_locus", "=", True))
        part_df = pd.read_parquet(part, filters=row_filters).reset_index(drop=True)
        n0 += len(part_df)
        part_df, part_drops = label_and_filter(
            part_df, drop_truth_contradicted_by_short_reads=drop_truth_contradicted_by_short_reads)
        for name, count in part_drops.items():
            drops[name] = drops.get(name, 0) + count
        part_df["individual"] = individual_of_part(part)
        kept_parts.append(cap_rows(
            part_df, MAX_ALLELES_PER_SOURCE_PER_GENOTYPING_REGIME, zlib.crc32(os.path.basename(part).encode())))
        del part_df
    df = pd.concat(kept_parts, ignore_index=True)
    del kept_parts
    df.attrs[SOURCE_PARQUETS_ATTR] = _source_parquets_fingerprint(parts)  # read by assert_parquets_up_to_date
    # Every part records the current extraction version (checked above); parquet_contract_complaint reads this record.
    df.attrs[EXTRACTION_VERSION_ATTR] = EXTRACTION_VERSION
    if training_population == "all_loci":
        # Every part holds the current hash's sample (checked above); assert_parquets_up_to_date reads this record.
        df.attrs[HOM_REF_LOCI_SAMPLING_ATTR] = HOM_REF_LOCI_SAMPLING

    out_path = os.path.join(data_dir, BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION[training_population],
                            "%s.parquet" % branch)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_path)
    print("\n==================== %s branch ====================" % branch.upper())
    print("  input %d -> kept %d (%d representative, at most %d per source per genotyping regime; "
          "%d training-only quota top-up)"
          % (n0, len(df), int(df["representative"].sum()), MAX_ALLELES_PER_SOURCE_PER_GENOTYPING_REGIME,
             int((~df["representative"]).sum())))
    for k, v in drops.items():
        print("    dropped %-26s %d" % (k, v))
    print("  genotyping_regimes:", df["genotyping_regime"].value_counts().to_dict())
    print("  directions:", df["direction"].value_counts().to_dict())
    print("  wrote %d rows -> %s" % (len(df), out_path))


def heldout_data_dir_of(data_dir):
    """Returns the held-out data folder (``heldout.py``'s ``--data-dir``) that ``data_dir``'s promoted-sample links
    point into (``<it>/real_43/<sample>.parquet``), or ``data_eval_43`` when ``data_dir`` has no such link yet."""
    for sample in PROMOTED_HELDOUT_SAMPLES:
        link = os.path.join(data_dir, SOURCE_SUBDIR, "%s.parquet" % sample)
        if os.path.islink(link):
            return os.path.dirname(os.path.dirname(os.path.realpath(link)))
    return os.path.join(HERE, "data_eval_43")


def _link_promoted_heldout_samples(data_dir, heldout_data_dir, force, keep_hom_ref_loci=False):
    """Syncs the training subdir's promoted-sample symlinks to ``PROMOTED_HELDOUT_SAMPLES``.

    Builds each promoted sample's parquet via ``heldout.build_sample`` under ``<heldout_data_dir>/real_43/``
    if it isn't already there (same schema as a per-combo training parquet), then symlinks it into the
    training subdir instead of re-downloading; ``assemble_branch`` picks it up via its ``*.parquet``
    glob. A link to any other file (eg. into another held-out folder) is replaced. Imports ``heldout``
    lazily here (not at module level) since ``heldout`` itself imports ``dataset``. ``force`` and ``keep_hom_ref_loci`` are threaded through from ``main()`` so ``--force``
    also rebuilds promoted-sample parquets instead of silently reusing stale ones, and
    ``--keep-hom-ref-loci`` reaches these 50 of the 54 training sources too.

    Symlinks for samples no longer in the tuple are REMOVED. ``PROMOTED_HELDOUT_SAMPLES`` is a tuning
    knob, and de-promoting a sample puts it back in ``heldout.SAMPLES``; leaving its symlink behind
    would keep feeding it to training via that glob while the held-out benchmark scores it, which is
    train/eval leakage that no test catches (``dataset_tests`` compares the two Python lists, not the
    filesystem). Only symlinks are removed -- the real per-combo parquets are never touched.
    """
    import heldout
    sync_promoted_sample_links(data_dir, {
        sample: heldout.build_sample(sample, heldout_data_dir, force=force, keep_hom_ref_loci=keep_hom_ref_loci)
        for sample in PROMOTED_HELDOUT_SAMPLES})


def sync_promoted_sample_links(data_dir, parquet_by_sample):
    """Symlinks each promoted sample's parquet (``parquet_by_sample``) into ``data_dir``'s training subdir.

    A link to any other file is replaced, and links of samples not in ``PROMOTED_HELDOUT_SAMPLES`` are removed
    (see ``_link_promoted_heldout_samples``). Only symlinks are touched.
    """
    subdir = os.path.join(data_dir, SOURCE_SUBDIR)
    for sample, src in parquet_by_sample.items():
        dst = os.path.join(subdir, "%s.parquet" % sample)
        if os.path.islink(dst) and os.path.realpath(dst) != os.path.realpath(src):
            os.remove(dst)
        if not os.path.lexists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.abspath(src), dst)  # absolute, as a relative target would resolve from subdir
    orphaned = [p for p in sorted(glob.glob(os.path.join(subdir, "*.parquet")))
                if os.path.islink(p)
                and os.path.splitext(os.path.basename(p))[0] not in PROMOTED_HELDOUT_SAMPLES]
    for path in orphaned:
        os.remove(path)
    if orphaned:
        print("  unlinked %d de-promoted sample(s) from the training pool: %s"
              % (len(orphaned), ", ".join(os.path.basename(p) for p in orphaned)))


def _upstream_source_files(data_dir):
    """Returns everything the assembled branch parquets derive from, for the freshness comparison.

    Two layers, because ``assemble_branch`` reads the per-combo parquets and those read the downloads:

    - the per-combo parquets themselves (``data_dir/<SOURCE_SUBDIR>/*.parquet``, promoted-sample
      symlinks included). Rebuilding one of these without re-running ``assemble_branch`` leaves the
      branch parquet older than its own direct input, which no JSON/TSV mtime reflects.
    - the raw EH JSON shards, truth-genotypes TSVs and high-confidence BEDs for the training combos (under
      ``data_dir/<SOURCE_SUBDIR>/_downloads``) and for the promoted held-out samples (under
      ``<heldout_data_dir_of(data_dir)>/real_43/_downloads/<sample>``). Only the promoted samples' download dirs are
      scanned there -- the other held-out samples never feed the training pool, so a newer download
      of one of them must not flag the pool as stale.
    """
    files = glob.glob(os.path.join(data_dir, SOURCE_SUBDIR, "*.parquet"))
    combo_dl = os.path.join(data_dir, SOURCE_SUBDIR, "_downloads")
    files += glob.glob(os.path.join(combo_dl, "**", "*.json.gz"), recursive=True)
    files += glob.glob(os.path.join(combo_dl, "**", "*.tandem_repeat_genotypes.tsv.gz"), recursive=True)
    files += glob.glob(os.path.join(combo_dl, "**", "*.dip.bed.gz"), recursive=True)
    heldout_downloads = os.path.join(heldout_data_dir_of(data_dir), "real_43", "_downloads")
    for sample in PROMOTED_HELDOUT_SAMPLES:
        sample_dl = os.path.join(heldout_downloads, sample)
        files += glob.glob(os.path.join(sample_dl, "*.json.gz"))
        files += glob.glob(os.path.join(sample_dl, "*.tandem_repeat_genotypes.tsv.gz"))
        files += glob.glob(os.path.join(sample_dl, "*.dip.bed.gz"))
    return files


def command_that_builds_branch_parquets(data_dir, parquet_subdir):
    """The ``dataset.py`` command, in backquotes, that (re)builds ``data_dir/<parquet_subdir>/``.

    No ``--force``: a plain run rebuilds every per-source parquet whose sources changed or that is off-contract
    (``_parquet_reusable``) and always re-assembles, while ``--force`` would rebuild (and re-download) them all.
    The commands pass ``--keep-hom-ref-loci`` for the all-loci population, and for today's once the per-source
    parquets keep the hom-ref loci: a rebuild without it would replace them with variant-only parquets. A rebuilt
    per-source parquet has to be marked again before the assembly, so the build, marking and assembly are separate
    commands (``_build_mark_and_assemble_commands``). A folder that holds spiked samples (``holds_spiked_samples``) is
    rebuilt by ``simulated_expansions/add_to_training_tables.py``, and one whose per-source parquets were built with the
    homopolymer hand-off fix (``built_with_homopolymer_handoff_fix``) by
    ``build_per_source_parquets_with_homopolymer_handoff_fix.py`` (a ``dataset.py`` run would replace them with plain
    e90307c tables). ``dataset.py`` refuses a per-source parquet whose record of sources names another EH run's JSONs,
    or an EH build it no longer counts as current (``_eh_run_only_hail_batch_rebuilds``), so it cannot assemble a folder
    holding one: its per-source parquets are rebuilt from that run on Hail Batch (``_hail_batch_rebuild_commands``),
    and the training tables are assembled by the homopolymer hand-off builder in its own ``--out-data-dir``, the folder
    to pass as ``--data-dir`` instead.
    """
    population = {s: p for p, s in BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION.items()}[parquet_subdir]
    if holds_spiked_samples(data_dir):
        command = ("python3 simulated_expansions/add_to_training_tables.py --base-data-dir <the data folder its "
                   "per-source parquets link to> --spiked-tables-dir <each folder of spiked samples' tables, as "
                   "train_model.sh's SPIKED_TABLES_DIRS> --out-data-dir %s" % data_dir)
        if population != "variant_loci":
            command += " --training-population %s" % population
        return "`%s`" % command
    parts = sorted(glob.glob(os.path.join(data_dir, SOURCE_SUBDIR, "*.parquet")))
    if any(built_with_homopolymer_handoff_fix(p) for p in parts):
        return ("`python3 build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly --out-data-dir %s "
                "--out-heldout-data-dir <its held-out folder> <the --current-*/--old-* folders it was built from>` "
                "(after rebuilding the per-source parquets it reads), then check_truth_genotypes_against_short_reads.py "
                "(its jobs, then --mark) on both output folders, then the same command without --skip-assembly, as in "
                "README.md's Building the training tables" % data_dir)
    eh_results_root = next((root for root in map(_eh_run_only_hail_batch_rebuilds, parts) if root), None)
    if eh_results_root:
        return ("%s, then (after the marking of its output folders) the same hand-off command without --skip-assembly "
                "(which assembles the training tables in its --out-data-dir, not in %s, whose per-source parquets "
                "dataset.py refuses: pass that folder as --data-dir instead)"
                % (_hail_batch_rebuild_commands(eh_results_root, data_dir, "<its held-out data folder>"), data_dir))
    return _build_mark_and_assemble_commands(
        data_dir, population != "variant_loci" or any(parquet_keeps_hom_ref_loci(p) for p in parts), [population])


def _build_mark_and_assemble_commands(data_dir, keep_hom_ref_loci, training_populations):
    """Returns the commands, each in backquotes, that rebuild ``data_dir``'s per-source parquets (``--build-only``),
    mark them (``check_truth_genotypes_against_short_reads_command``) and assemble its ``training_populations``.

    The marking sits between the two because a rebuilt per-source parquet loses its short-read truth marks and the
    assembly refuses unmarked parquets (``assert_parquets_were_checked_against_short_reads``).
    """
    options = "--data-dir %s%s" % (data_dir, " --keep-hom-ref-loci" if keep_hom_ref_loci else "")
    populations = ("" if list(training_populations) in ([], ["variant_loci"])
                   else "".join(" --training-population %s" % p for p in training_populations))
    return ("`python3 dataset.py --build-only %s`, then `%s` (after its measuring jobs: the same without --mark), "
            "then `python3 dataset.py %s%s`"
            % (options,
               check_truth_genotypes_against_short_reads_command(data_dir, heldout_data_dir_of(data_dir)), options,
               populations))


def check_truth_genotypes_against_short_reads_command(data_dir, heldout_data_dir):
    """Returns the command that marks the per-source parquets of ``data_dir`` and ``heldout_data_dir``."""
    return ("python3 check_truth_genotypes_against_short_reads.py --mark --data-dir %s --heldout-data-dir %s"
            % (data_dir, heldout_data_dir))


def assert_parquets_up_to_date(data_dir, branches=("quick", "full"), parquet_subdir="parquet"):
    """Exits nonzero if a branch parquet (``data_dir/<parquet_subdir>/<branch>.parquet``) is missing, older than an
    upstream JSON/TSV, assembled from other per-source parquets than there now, off-contract, or (for the all-loci
    population) holds hom-ref loci sampled by another hash.

    A guard for the downstream train/report steps, covering four kinds of staleness:

    - **Refreshed inputs**: an upstream file whose mtime is newer than the branch parquet -- an EH
      JSON or truth-genotypes TSV that was re-downloaded, or a per-combo parquet that was rebuilt
      (see ``_upstream_source_files``) -- after the branch parquet was assembled.
    - **Other per-source parquets**: a branch parquet whose metadata does not record the fingerprint of the per-source
      parquets there now (``SOURCE_PARQUETS_ATTR``, recorded by ``assemble_branch``): one was removed or added, or a
      link was pointed at another file, since it was assembled, which leaves no file newer than it when the new
      target is older.
    - **Contract drift**: a parquet missing a feature column the contract has since gained, holding
      float32 feature columns from the old downcasting pipeline, or recording another ``EXTRACTION_VERSION``
      (``parquet_contract_complaint``).
    - **Another hom-ref sample**: an all-loci branch parquet whose metadata does not record the current hom-ref
      sampling hash (``HOM_REF_LOCI_SAMPLING``, recorded by ``assemble_branch``), so it holds other hom-ref loci
      than the assembly would take from the per-source parquets now (``lacks_current_all_loci_sample``).

    A changed FORMULA for a column that already exists (e.g. editing ``eh_json.py``'s ``flanking_frac``
    expression) touches no upstream file's mtime and no column name, so a parquet built by the old code passes
    unless ``EXTRACTION_VERSION`` is increased with the change. Then ``parquet_contract_complaint`` refuses it, and
    the commands of ``_build_mark_and_assemble_commands`` rebuild, mark and assemble the per-source parquets.

    Raises ``SystemExit`` with an actionable message rather than silently training on stale data.
    """
    upstream = _upstream_source_files(data_dir)
    source_parquets = _source_parquets_fingerprint(glob.glob(os.path.join(data_dir, SOURCE_SUBDIR, "*.parquet")))
    for branch in branches:
        parquet = os.path.join(data_dir, parquet_subdir, "%s.parquet" % branch)
        if not os.path.exists(parquet):
            sys.exit("ERROR: %s is missing -- run %s to build the parquets before training/reporting."
                     % (parquet, command_that_builds_branch_parquets(data_dir, parquet_subdir)))
        pq_mtime = os.path.getmtime(parquet)
        # A link to a per-source parquet that has since been removed counts as stale, so it gets the rebuild command.
        newer = sorted(f for f in upstream if not os.path.exists(f) or os.path.getmtime(f) > pq_mtime)
        if newer:
            sys.exit("ERROR: %s is STALE -- %d upstream file(s) are newer than it (e.g. %s). "
                     "Re-run %s to rebuild it."
                     % (parquet, len(newer), newer[0], command_that_builds_branch_parquets(data_dir, parquet_subdir)))
        if pd.read_parquet(parquet, columns=[]).attrs.get(SOURCE_PARQUETS_ATTR) != source_parquets:
            sys.exit("ERROR: %s does not record being assembled from the per-source parquets in %s now: one was "
                     "removed, added or linked to another file since, or it was assembled before this was recorded. "
                     "Re-run %s to rebuild it."
                     % (parquet, os.path.join(data_dir, SOURCE_SUBDIR),
                        command_that_builds_branch_parquets(data_dir, parquet_subdir)))
        complaint = parquet_contract_complaint(parquet)
        if complaint:
            sys.exit("ERROR: %s does not match the current feature contract -- %s. Re-run %s to rebuild it."
                     % (parquet, complaint, command_that_builds_branch_parquets(data_dir, parquet_subdir)))
        if lacks_current_all_loci_sample(
                parquet, keep_hom_ref_loci=parquet_subdir == BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION["all_loci"]):
            sys.exit("ERROR: %s does not record hom-ref loci sampled by the current hash (%s). Re-run %s to rebuild it."
                     % (parquet, HOM_REF_LOCI_SAMPLING, command_that_builds_branch_parquets(data_dir, parquet_subdir)))
    print("  parquet freshness OK: %s newer than all %d upstream source file(s)"
          % (", ".join(branches), len(upstream)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    parser.add_argument("--heldout-data-dir",
                        help="heldout.py's --data-dir, where the promoted samples' parquets are built and linked from "
                             "(default: the folder --data-dir's promoted-sample links point into, else data_eval_43)")
    parser.add_argument("--force", action="store_true", help="rebuild even if parquets exist")
    parser.add_argument("--keep-hom-ref-loci", action="store_true",
                        help="also keep a sample of the loci where the truth equals the reference, with the "
                             "all-loci columns; parquets built without them, or with them sampled by another hash, "
                             "are rebuilt")
    parser.add_argument("--training-population", choices=sorted(BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION),
                        action="append",
                        help="which branch parquets to assemble: variant_loci (today's recipe, data/parquet/) "
                             "and/or all_loci (data/parquet_all_loci/, needs --keep-hom-ref-loci parquets); "
                             "repeatable; default variant_loci")
    parser.add_argument("--keep-truth-labels-contradicted-by-short-reads", action="store_true",
                        help="train on every truth label, including those at loci where the person's own short reads "
                             "contradict the truth genotype (check_truth_genotypes_against_short_reads.py); by default "
                             "they are left out and every per-source parquet must have been checked")
    parser.add_argument("--build-only", action="store_true",
                        help="only download + build the per-source parquets, so they can be marked by "
                             "check_truth_genotypes_against_short_reads.py --mark before the assembly")
    args = parser.parse_args()
    if holds_spiked_samples(args.data_dir):
        parser.error("%s holds spiked samples' parquets: rebuild it with %s, as building here would write through its "
                     "links into the data folder they point to"
                     % (args.data_dir, " and ".join(
                         command_that_builds_branch_parquets(args.data_dir,
                                                             BRANCH_PARQUET_SUBDIR_BY_TRAINING_POPULATION[population])
                         for population in args.training_population or ["variant_loci"])))
    # Checked before building: without the flag, every per-source parquet that needs rebuilding would come out
    # variant-only, and only the all-loci assembly after that would fail.
    if "all_loci" in (args.training_population or []) and not args.keep_hom_ref_loci:
        parser.error("--training-population all_loci needs --keep-hom-ref-loci")

    for sample, cov_label, sample_label in COMBOS:
        build_combo(SOURCE_SUBDIR, sample, cov_label, sample_label, args.data_dir, args.force,
                    keep_hom_ref_loci=args.keep_hom_ref_loci)
    _link_promoted_heldout_samples(args.data_dir, args.heldout_data_dir or heldout_data_dir_of(args.data_dir),
                                   args.force, keep_hom_ref_loci=args.keep_hom_ref_loci)
    if args.build_only:
        return
    for training_population in args.training_population or ["variant_loci"]:
        for branch in ("quick", "full"):
            assemble_branch(args.data_dir, branch, SOURCE_SUBDIR, training_population=training_population,
                            drop_truth_contradicted_by_short_reads=not args.keep_truth_labels_contradicted_by_short_reads)


if __name__ == "__main__":
    main()
