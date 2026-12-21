"""Tests for dataset.py: truth loading/joining, filtering, freshness checks, combo assembly.

Network-touching helpers (``_gcs_stat``, ``_list_json_inputs``, ``_download``, ``_bw2_head_sha``) are
exercised by mocking ``subprocess.run`` / ``os.path`` rather than hitting GCS or git.
"""

import glob
import gzip
import io
import itertools
import json
import os
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

import check_truth_genotypes_against_short_reads
import dataset
import eh_json_tests
import features
import heldout


def with_extraction_version(df):
    """Records the current ``dataset.EXTRACTION_VERSION`` in ``df``'s attrs, as
    ``dataset.extract_rows_and_join_truth`` does, so a parquet written from it passes that check of
    ``dataset.parquet_contract_complaint``; returns ``df``. Shared with ``heldout_tests``."""
    df.attrs[dataset.EXTRACTION_VERSION_ATTR] = dataset.EXTRACTION_VERSION
    return df


def write_contract_parquet(path, n_rows=1):
    """Writes a minimal parquet that satisfies the current feature contract (all columns, float64, the current
    extraction version).

    ``dataset._parquet_reusable`` / ``assert_parquets_up_to_date`` reject a parquet that is missing a
    contract column, holds float32 feature columns or records another extraction version, so a cache-hit fixture has
    to be contract-clean or it is (correctly) treated as needing a rebuild. Shared with ``heldout_tests``.
    """
    stored = features.raw_columns_needed(features.FULL_FEATURES)
    df = with_extraction_version(pd.DataFrame({c: np.ones(n_rows, dtype=np.float64) for c in stored}))
    df["has_own_quality_metrics"] = True  # not a feature, but part of what the extractor produces
    df.to_parquet(path, index=False)
    return df


def record_source_parquets(data_dir, df):
    """Records in ``df`` the fingerprint of the per-source parquets ``data_dir`` holds now, as
    ``dataset.assemble_branch`` does, so a branch parquet written from it passes that check of
    ``dataset.assert_parquets_up_to_date``; returns ``df``."""
    df.attrs[dataset.SOURCE_PARQUETS_ATTR] = dataset._source_parquets_fingerprint(
        glob.glob(os.path.join(data_dir, dataset.SOURCE_SUBDIR, "*.parquet")))
    return df


def _gz_tsv(path, rows):
    """Writes ``rows`` (list of dicts) as a gzip tab-separated file with a header row."""
    df = pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False, compression="gzip")


def extract_rows_through_locus_filter(rows):
    """Returns a stand-in for ``eh_json.extract_rows`` that yields the already-extracted ``rows`` as the real one
    does: each locus is first offered to the caller's ``locus_filter`` and its rows are yielded only if it passes.

    Each locus is offered as a full-genotyper record, which ``extract_rows_and_join_truth``'s filter never thins by
    the hom-ref sampling rate, so the rows of every locus the filter would parse reach ``_kept_rows_of_locus``.
    """
    def extract_rows(path, sample_id=None, locus_filter=None):
        for locus_id, locus_rows in itertools.groupby(rows, key=lambda row: row["locus_id"]):
            if locus_filter is None or locus_filter({"LocusId": locus_id, "Variants": {"v": {}}}):
                yield from locus_rows
    return extract_rows


def _write_truth_tsv_and_bed(path, rows, bed_lines=("chr1\t0\t1000", "chrM\t0\t1000")):
    """Writes a truth TSV whose Start0Based/End/Motif come from each LocusId ("1-3-4-A" -> 3, 4, A), plus
    a high-confidence BED next to it, and returns the BED's path."""
    for row in rows:
        start, end, motif = row["LocusId"].split("-")[1:4]
        row.setdefault("Start0Based", int(start))
        row.setdefault("End", int(end))
        row.setdefault("Motif", motif)
    _gz_tsv(path, rows)
    bed_path = path + ".bed"
    with open(bed_path, "w") as f:
        f.write("\n".join(bed_lines) + "\n")
    return bed_path


class SizeBinLabelTest(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(dataset._size_bin_label(0), "0-20")
        self.assertEqual(dataset._size_bin_label(19), "0-20")
        self.assertEqual(dataset._size_bin_label(20), "20-50")
        self.assertEqual(dataset._size_bin_label(99), "50-100")
        self.assertEqual(dataset._size_bin_label(199), "100-200")
        self.assertEqual(dataset._size_bin_label(200), "200+")
        self.assertEqual(dataset._size_bin_label(10000), "200+")

    def test_negative_is_unmatched(self):
        self.assertEqual(dataset._size_bin_label(-1), "?")


class QuotaSampleTest(unittest.TestCase):
    def test_small_cells_are_kept_whole_and_large_cells_share_the_rest(self):
        # 900 homopolymer rows called at 20 bp, 100 non-homopolymer rows called at 70 x 3 = 210 bp.
        motif = np.array([1] * 900 + [3] * 100, dtype=float)
        eh = np.array([20] * 900 + [70] * 100, dtype=float)
        idx = np.arange(1000)
        out = dataset.quota_sample(motif, eh, idx, 300, 1)
        self.assertEqual((out >= 900).sum(), 100)    # the rare cell keeps all of its rows
        self.assertEqual((out < 900).sum(), 200)     # the common cell gets the remaining quota
        self.assertTrue(np.all(np.diff(out) > 0))   # sorted, no duplicates
        np.testing.assert_array_equal(out, dataset.quota_sample(motif, eh, idx, 300, 1))

    def test_motif_size_categories_give_each_motif_size_its_own_cells(self):
        # Called at the same size (60 bp, one size bin): 600 homopolymer, 300 dinucleotide, 100 hexanucleotide rows.
        motif = np.array([1] * 600 + [2] * 300 + [6] * 100, dtype=float)
        eh = 60 / motif
        idx = np.arange(1000)
        default = dataset.quota_sample(motif, eh, idx, 300, 1)
        by_category = dataset.quota_sample(motif, eh, idx, 300, 1, by_motif_size_category=True)
        # Default: homopolymer or not, so two cells of 150 and the hexanucleotides share the non-homopolymer cell.
        self.assertEqual(int((motif[default] == 1).sum()), 150)
        # By category: three cells of 100, the hexanucleotide cell whole.
        self.assertEqual([int((motif[by_category] == m).sum()) for m in (1, 2, 6)], [100, 100, 100])
        cells = dataset.quota_cells(motif, eh, idx, by_motif_size_category=True)
        self.assertEqual(len(np.unique(cells)), 3)
        np.testing.assert_array_equal(dataset.quota_cells(motif, eh, idx), dataset.quota_cells(motif, eh, idx, False))

    def test_no_cap_or_small_pool_returns_the_pool(self):
        motif, eh, idx = np.ones(10), np.full(10, 5.0), np.arange(10)
        np.testing.assert_array_equal(dataset.quota_sample(motif, eh, idx, None, 1), idx)
        np.testing.assert_array_equal(dataset.quota_sample(motif, eh, idx, 50, 1), idx)

    def test_per_source_cap_keeps_a_uniform_sample_plus_a_training_only_top_up(self):
        df = pd.DataFrame({"genotyping_regime": ["quick"] * 1000 + ["full_spanning"] * 5,
                           "motif_size": [1] * 950 + [3] * 50 + [1] * 5,
                           "eh": [20] * 950 + [70] * 50 + [20] * 5,
                           "row": range(1005)})
        out = dataset._cap_rows_per_genotyping_regime(df, 200, 1)
        quick, rep = out["genotyping_regime"] == "quick", out["representative"]
        self.assertEqual((quick & rep).sum(), 200)                      # uniform sample, the cap
        self.assertEqual((quick & (out["motif_size"] == 3)).sum(), 50)  # the rare cell is whole ...
        self.assertEqual((quick & (out["motif_size"] == 3) & rep).sum() + (quick & ~rep).sum(), 50)  # ... via the top-up
        self.assertFalse(out["row"].duplicated().any())
        self.assertTrue(out["row"].is_monotonic_increasing)
        self.assertEqual(((~quick) & rep).sum(), 5)                     # a small regime stays whole

    def test_top_up_counts_rows_already_chosen(self):
        motif, eh = np.array([1.0] * 90 + [3.0] * 10), np.array([20.0] * 90 + [70.0] * 10)
        idx = np.arange(100)
        chosen = np.array([0, 1, 95])                                   # one rare row already chosen
        extra = dataset._quota_top_up(motif, eh, idx, chosen, 20, 1)
        self.assertFalse(np.isin(extra, chosen).any())
        self.assertEqual(int((extra >= 90).sum()), 9)                   # the rare cell reaches all 10

    def test_top_up_preserves_rare_motif_size_categories_by_default(self):
        # 900 dinucleotide rows + 15 motif-6 rows + 10 motif-25 rows at the same called size (150 bp):
        # 2-group top-up would lump motifs 2, 6, and 25 together and drop every motif-6 and motif-25 row.
        motif = np.array([2.0] * 900 + [6.0] * 15 + [25.0] * 10)
        eh = 150 / motif
        idx = np.arange(motif.size)
        chosen = np.arange(100)                                         # uniform sample hit only motif 2
        self.assertEqual(dataset._quota_top_up(motif, eh, idx, chosen, 100, 1, by_motif_size_category=False).size, 0)
        extra = dataset._quota_top_up(motif, eh, idx, chosen, 100, 1)
        self.assertEqual(int((motif[extra] == 6.0).sum()), 15)          # every motif-6 row kept
        self.assertEqual(int((motif[extra] == 25.0).sum()), 10)         # every motif-25 row kept

    def test_label_and_filter_records_hom_twin_true_when_requested(self):
        df = pd.DataFrame({
            "locus_id": ["1-100-130-CAG", "1-100-130-CAG", "1-200-230-CAG"],
            "eh": [10.0, 10.0, 15.0],
            "true": [10.0, 50.0, 15.0],
            "motif_size": [3.0, 3.0, 3.0],
            "has_own_quality_metrics": [True, False, True],
            "genotyping_branch": ["quick", "quick", "quick"],
            "spanning_at_called": [10.0, 10.0, 10.0],
        })
        kept_default, _ = dataset.label_and_filter(df)
        self.assertNotIn("hom_twin_true", kept_default.columns)
        kept, _ = dataset.label_and_filter(df, keep_hom_twin_true=True)
        self.assertEqual(len(kept), 2)
        # First row is hom 10/10 on true 10/50 -> relabeled true=50, hom_twin_true=10.
        self.assertEqual(float(kept.loc[0, "true"]), 50.0)
        self.assertEqual(float(kept.loc[0, "hom_twin_true"]), 10.0)
        # Second row has no dropped twin -> hom_twin_true is NaN.
        self.assertTrue(np.isnan(kept.loc[1, "hom_twin_true"]))


class IndividualOfPartTest(unittest.TestCase):
    def test_coverage_variants_of_one_person_share_an_individual(self):
        self.assertEqual({dataset.individual_of_part("/d/HG002_%s.parquet" % c) for c in ("10x", "20x", "31x")},
                         {"HG002"})
        self.assertEqual(dataset.individual_of_part("/d/CHM1_CHM13_46x.parquet"), "CHM1_CHM13")
        self.assertEqual(dataset.individual_of_part("/d/NA12878.parquet"), "NA12878")


class ChromFromLocusTest(unittest.TestCase):
    def test_valid_and_invalid(self):
        locus = pd.Series(["1-100-200-ATG", "chr2-5-10-A", "chrX-1-2-A", "chrM-1-2-A", "chrUn-1-2-A"])
        out = dataset._chrom_from_locus(locus)
        self.assertEqual(list(out[:3]), ["1", "2", "X"])
        self.assertTrue(out[3:].isna().all())


class LoadTruthFromGenotypesTsvTest(unittest.TestCase):
    def test_reshape_wide_to_long_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "truth.tsv.gz")
            bed = _write_truth_tsv_and_bed(path, [
                {"LocusId": "1-1-2-A", "Chrom": "chr1", "NumRepeatsInReference": 1,
                 "NumRepeatsShortAllele": 5, "NumRepeatsLongAllele": 9,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 0.9},
                {"LocusId": "1-3-4-A", "Chrom": "chr1", "NumRepeatsInReference": 1,
                 "NumRepeatsShortAllele": 2, "NumRepeatsLongAllele": 2,
                 "RepeatPurityShortAllele": 0.8, "RepeatPurityLongAllele": 0.8},
                # exact duplicate row -- must be collapsed by drop_duplicates("LocusId")
                {"LocusId": "1-3-4-A", "Chrom": "chr1", "NumRepeatsInReference": 1,
                 "NumRepeatsShortAllele": 2, "NumRepeatsLongAllele": 2,
                 "RepeatPurityShortAllele": 0.8, "RepeatPurityLongAllele": 0.8},
            ])
            out, _, _ = dataset._load_truth_from_genotypes_tsv(path, bed)
            self.assertEqual(len(out), 4)  # 2 unique loci x 2 alleles, not 3 x 2
            self.assertEqual(list(out.columns), ["LocusId", "allele_rank", "true", "purity"])
            row = out[(out["LocusId"] == "1-1-2-A") & (out["allele_rank"] == 0)].iloc[0]
            self.assertEqual(row["true"], 5)
            self.assertEqual(row["purity"], 1.0)
            row =out[(out["LocusId"] == "1-1-2-A") & (out["allele_rank"] == 1)].iloc[0]
            self.assertEqual(row["true"], 9)

    def test_filters_drop_hom_ref_nonprimary_and_unparseable(self):
        # Only the one variant primary-contig locus is trained on; the hom-ref one still counts as a
        # truth locus for the catalog-agreement check. chr prefixes are stripped.
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "truth.tsv.gz")
            bed = _write_truth_tsv_and_bed(path, [
                {"LocusId": "1-1-2-A", "Chrom": "chr1", "NumRepeatsInReference": 5,  # hom-ref -> drop
                 "NumRepeatsShortAllele": 5, "NumRepeatsLongAllele": 5,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0},
                {"LocusId": "chr1-3-4-A", "Chrom": "chr1", "NumRepeatsInReference": 5,  # variant -> keep
                 "NumRepeatsShortAllele": 5, "NumRepeatsLongAllele": 9,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 0.9},
                {"LocusId": "M-1-2-A", "Chrom": "chrM", "NumRepeatsInReference": 1,  # non-primary -> drop
                 "NumRepeatsShortAllele": 2, "NumRepeatsLongAllele": 4,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0},
                {"LocusId": "1-9-9-A", "Chrom": "chr1", "NumRepeatsInReference": 1,  # unparseable -> drop
                 "NumRepeatsShortAllele": "NA", "NumRepeatsLongAllele": 4,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0},
            ])
            out, truth_locus_ids, _ = dataset._load_truth_from_genotypes_tsv(path, bed)
            self.assertEqual(set(out["LocusId"]), {"1-3-4-A"})
            self.assertEqual(len(out), 2)  # the one kept locus -> Short + Long allele rows
            self.assertEqual(truth_locus_ids, {"1-1-2-A", "1-3-4-A"})

    def test_drops_loci_not_wholly_inside_one_high_confidence_region(self):
        row = {"Chrom": "chr1", "NumRepeatsInReference": 5, "NumRepeatsShortAllele": 5,
               "NumRepeatsLongAllele": 9, "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "truth.tsv.gz")
            bed = _write_truth_tsv_and_bed(path, [
                dict(row, LocusId="1-10-20-A"),    # inside the first region -> keep
                dict(row, LocusId="1-90-110-A"),   # straddles the first region's end -> drop
                dict(row, LocusId="1-150-160-A"),  # in the gap between regions -> drop
                dict(row, LocusId="1-200-300-A"),  # exactly the second region -> keep
                dict(row, LocusId="1-95-205-A"),   # spans both regions and the gap -> drop
                dict(row, LocusId="2-10-20-A", Chrom="chr2"),  # chromosome absent from the BED -> drop
            ], bed_lines=("chr1\t200\t300", "chr1\t0\t100"))  # unsorted on purpose
            out, truth_locus_ids, _ = dataset._load_truth_from_genotypes_tsv(path, bed)
            self.assertEqual(truth_locus_ids, {"1-10-20-A", "1-200-300-A"})
            self.assertEqual(set(out["LocusId"]), {"1-10-20-A", "1-200-300-A"})

    def test_loci_eh_skips_for_the_read_length_are_not_truth_loci(self):
        # With 40 bp reads EH skips a reference region wider than 80 bp or a motif longer than 20 bp.
        row = {"Chrom": "chr1", "NumRepeatsInReference": 5, "NumRepeatsShortAllele": 5,
               "NumRepeatsLongAllele": 9, "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "truth.tsv.gz")
            bed = _write_truth_tsv_and_bed(path, [
                dict(row, LocusId="1-10-90-A"),                       # 80 bp wide -> genotyped
                dict(row, LocusId="1-100-181-A"),                     # 81 bp wide -> skipped
                dict(row, LocusId="1-200-242-%s" % ("C" * 21)),       # 21 bp motif -> skipped
            ])
            out, truth_locus_ids, _ = dataset._load_truth_from_genotypes_tsv(path, bed, eh_read_length=40)
            self.assertEqual(truth_locus_ids, {"1-10-90-A"})
            self.assertEqual(len(set(out["LocusId"])), 3)  # still in the truth used for the join


class JoinTruthTest(unittest.TestCase):
    def test_joins_on_locus_and_rank(self):
        json_df = pd.DataFrame({"locus_id": ["1-1-2-A", "1-1-2-A"], "allele_rank": [0, 1], "eh": [10, 20]})
        tsv_df = pd.DataFrame({"LocusId": ["1-1-2-A", "1-1-2-A"], "allele_rank": [0, 1], "true": [9, 21],
                              "purity": [1.0, 1.0]})
        merged = dataset._join_truth(json_df, tsv_df)
        self.assertEqual(list(merged["true"]), [9, 21])
        self.assertNotIn("LocusId", merged.columns)

    def test_unmatched_json_row_gets_nan_truth(self):
        json_df = pd.DataFrame({"locus_id": ["1-1-2-A"], "allele_rank": [0], "eh": [10]})
        tsv_df = pd.DataFrame({"LocusId": [], "allele_rank": [], "true": [], "purity": []})
        merged = dataset._join_truth(json_df, tsv_df)
        self.assertTrue(pd.isna(merged["true"].iloc[0]))

    def test_duplicate_json_key_raises(self):
        json_df = pd.DataFrame({"locus_id": ["1-1-2-A", "1-1-2-A"], "allele_rank": [0, 0], "eh": [10, 11]})
        tsv_df = pd.DataFrame({"LocusId": ["1-1-2-A"], "allele_rank": [0], "true": [9], "purity": [1.0]})
        with self.assertRaises(AssertionError):
            dataset._join_truth(json_df, tsv_df)


class ExtractRowsAndJoinTruthTest(unittest.TestCase):
    TRUTH_DF = pd.DataFrame({"LocusId": ["1-1-2-A", "1-1-2-A"], "allele_rank": [0, 1], "true": [9.0, 21.0],
                             "purity": [1.0, 1.0]})

    def _run(self, rows, truth_df=None):
        truth_df = self.TRUTH_DF if truth_df is None else truth_df
        with mock.patch.object(dataset.eh_json, "extract_rows", side_effect=extract_rows_through_locus_filter(rows)), \
             mock.patch.object(dataset.eh_json, "typical_read_length_in_file", return_value=150), \
             mock.patch.object(dataset, "_load_truth_from_genotypes_tsv",
                               return_value=(truth_df.copy(), {"1-1-2-A", "1-5-6-A"}, None)) as load, \
             mock.patch.object(dataset, "_assert_catalog_agreement") as check:
            merged = dataset.extract_rows_and_join_truth(["a.json.gz"], "t.tsv.gz", "t.bed.gz", "S", "unit")
            self.assertEqual(load.call_args[0][2], 150)  # the JSON's read length reaches the truth loader
            return merged, check

    def test_rows_spanning_several_chunks_are_all_kept(self):
        # Each locus fills a chunk of its own, so the result concatenates two chunks.
        rows = [{"locus_id": locus_id, "allele_rank": rank, "eh": eh}
                for locus_id, rank, eh in (("1-1-2-A", 0, 10.0), ("1-1-2-A", 1, 11.0), ("1-3-4-A", 0, 12.0))]
        truth_df = pd.concat([self.TRUTH_DF, pd.DataFrame({"LocusId": ["1-3-4-A"], "allele_rank": [0], "true": [12.0],
                                                           "purity": [1.0]})],
                             ignore_index=True)
        with mock.patch.object(dataset, "_ROWS_PER_CHUNK", 1):
            merged, _ = self._run(rows, truth_df)
        self.assertEqual(list(merged["locus_id"]), ["1-1-2-A", "1-1-2-A", "1-3-4-A"])
        self.assertEqual(list(merged["eh"]), [10.0, 11.0, 12.0])

    def test_keeps_only_rows_at_variant_truth_loci_and_strips_chr(self):
        rows = [{"locus_id": "chr1-1-2-A", "allele_rank": 0, "eh": 10.0},
                {"locus_id": "chr1-1-2-A", "allele_rank": 1, "eh": 20.0},
                {"locus_id": "chr1-5-6-A", "allele_rank": 0, "eh": 5.0},   # hom-ref in truth -> dropped
                {"locus_id": "chr1-9-9-A", "allele_rank": 0, "eh": 5.0}]   # no truth -> dropped
        merged, check = self._run(rows)
        self.assertEqual(list(merged["locus_id"]), ["1-1-2-A", "1-1-2-A"])
        self.assertEqual(list(merged["true"]), [9.0, 21.0])
        # The agreement check sees every JSON locus, not just the kept ones.
        self.assertEqual(check.call_args[0][0], {"1-1-2-A", "1-5-6-A", "1-9-9-A"})

    def test_no_row_at_a_variant_truth_locus_raises(self):
        with self.assertRaises(RuntimeError):
            self._run([{"locus_id": "X-1-2-A", "allele_rank": 0, "eh": 10.0}])


class AssertCatalogAgreementTest(unittest.TestCase):
    def test_agreement_within_tolerance_does_not_raise(self):
        loci = {"1-%d-2-A" % i for i in range(100)}
        truth_df = pd.DataFrame({"LocusId": sorted(loci), "true": [10] * 100})
        dataset._assert_catalog_agreement(loci, loci, truth_df, "unit")  # must not raise

    def test_size_bins_only_count_truth_loci(self):
        # 10 large-allele variant loci, 9 of them left out of truth_locus_ids (EH skipped them); the one
        # truth locus is missing from the JSON, so its bin is 100% missing, not 1 in 10.
        truth_df = pd.DataFrame({"LocusId": ["1-%d-2-A" % i for i in range(10)], "true": [300] * 10})
        json_loci = {"1-%d-9-A" % i for i in range(1000)}
        truth_loci = {"1-0-2-A"} | {"1-%d-9-A" % i for i in range(1000)}
        with self.assertRaisesRegex(RuntimeError, "100.0% missing"):
            dataset._assert_catalog_agreement(json_loci, truth_loci, truth_df, "unit")

    def test_loci_only_in_json_are_not_counted(self):
        truth_df = pd.DataFrame({"LocusId": ["1-0-2-A"], "true": [10]})
        json_loci = {"1-0-2-A"} | {"1-%d-9-A" % i for i in range(100)}
        dataset._assert_catalog_agreement(json_loci, {"1-0-2-A"}, truth_df, "unit")  # must not raise

    def test_mismatch_beyond_tolerance_raises(self):
        truth_df = pd.DataFrame({"LocusId": ["1-0-2-A", "1-1-2-A", "1-2-2-A"], "true": [10, 300, 300]})
        with self.assertRaises(RuntimeError):
            dataset._assert_catalog_agreement({"1-0-2-A"}, set(truth_df["LocusId"]), truth_df, "unit")

    def test_missing_hom_ref_truth_loci_count_toward_the_global_gap(self):
        # Every variant locus is present, but most hom-ref truth loci are missing from the JSON.
        truth_df = pd.DataFrame({"LocusId": ["1-0-2-A"], "true": [10]})
        truth_loci = {"1-0-2-A"} | {"1-%d-5-A" % i for i in range(10)}
        with self.assertRaises(RuntimeError):
            dataset._assert_catalog_agreement({"1-0-2-A"}, truth_loci, truth_df, "unit")

    def test_no_truth_loci_is_a_no_op(self):
        dataset._assert_catalog_agreement({"1-0-2-A"}, set(), pd.DataFrame({"LocusId": [], "true": []}),
                                          "unit")


class LabelAndFilterTest(unittest.TestCase):
    def test_drops_and_labels(self):
        df = pd.DataFrame([
            {"locus_id": "chrM-1-2-A", "eh": 10.0, "true": 10.0,
             "motif_size": 1, "genotyping_branch": "quick", "spanning_at_called": 5},
            {"locus_id": "1-3-4-A", "eh": np.nan, "true": 10.0,
             "motif_size": 1, "genotyping_branch": "quick", "spanning_at_called": 5},
            {"locus_id": "1-5-6-A", "eh": -5.0, "true": 10.0,
             "motif_size": 1, "genotyping_branch": "quick", "spanning_at_called": 5},
            {"locus_id": "1-7-8-A", "eh": 10.0, "true": 10.0,
             "motif_size": 0, "genotyping_branch": "quick", "spanning_at_called": 5},
            {"locus_id": "1-9-10-A", "eh": 10.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5},
            {"locus_id": "2-1-2-A", "eh": 14.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "full", "spanning_at_called": 0},
        ])
        kept, drops = dataset.label_and_filter(df)
        self.assertEqual(drops, {"chrM_or_unknown_contig": 1,
                                 "missing_eh_or_true": 1, "nonpositive_eh_or_true": 1,
                                 "missing_motif_size": 1, "no_own_quality_metrics": 0,
                                 "truth_contradicted_by_short_reads": 0})
        self.assertEqual(len(kept), 2)
        self.assertEqual(sorted(kept["locus_id"]), ["1-9-10-A", "2-1-2-A"])
        # The is_negative_locus column of a parquet that records no extraction version is dropped.
        self.assertNotIn("is_negative_locus", dataset.label_and_filter(df.assign(is_negative_locus=False))[0].columns)
        quick_row = kept[kept["genotyping_branch"] == "quick"].iloc[0]
        self.assertEqual(quick_row["chrom"], "1")
        self.assertEqual(quick_row["genotyping_regime"], "quick")
        full_row = kept[kept["genotyping_branch"] == "full"].iloc[0]
        self.assertEqual(full_row["chrom"], "2")
        self.assertEqual(full_row["genotyping_regime"], "full_nonspanning")  # spanning_at_called == 0

    def _hom_pair(self, has_own):
        """A homozygous call's two rows: identical features, different truth alleles."""
        return pd.DataFrame([
            {"locus_id": "1-9-10-A", "eh": 20.0, "true": 18.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5,
             "allele_rank": 0, "has_own_quality_metrics": has_own[0]},
            {"locus_id": "1-9-10-A", "eh": 20.0, "true": 25.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5,
             "allele_rank": 1, "has_own_quality_metrics": has_own[1]},
        ])

    def test_drops_the_second_copy_of_a_homozygous_call(self):
        # EH scores one allele for a hom call, so the rank-1 row is dropped, but its truth allele is
        # folded into rank-0's target before dropping. Here eh=20 vs true=(18, 25) both fail tolerance
        # (motif=3 -> tol=1), and |log(20/25)| > |log(20/18)|, so rank-0 targets 25 (TOO_SHORT).
        kept, drops = dataset.label_and_filter(self._hom_pair([True, False]))
        self.assertEqual(drops["no_own_quality_metrics"], 1)
        self.assertEqual(list(kept["allele_rank"]), [0])
        self.assertEqual(list(kept["true"]), [25.0])
        self.assertEqual(list(kept["dir_code"]), [features.TOO_SHORT])
        self.assertAlmostEqual(kept["t"].iloc[0], np.log(20.0) - np.log(25.0))

    def test_the_relabeled_truth_allele_keeps_its_own_purity(self):
        kept, _ = dataset.label_and_filter(self._hom_pair([True, False]).assign(purity=[1.0, 0.9]))
        self.assertEqual((kept["true"].iloc[0], kept["purity"].iloc[0]), (25.0, 0.9))

    def test_relabels_hom_call_missed_het_expansion_for_direction_and_lcf(self):
        # 10/10 hom call on true 10/50 (missed expansion): rank-0 alone would be OK with t=0,
        # but folding rank-1's truth relabels it TOO_SHORT with true=50 and t=log(10/50).
        df = pd.DataFrame([
            {"locus_id": "1-9-10-CAG", "eh": 10.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 0, "has_own_quality_metrics": True},
            {"locus_id": "1-9-10-CAG", "eh": 10.0, "true": 50.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 1, "has_own_quality_metrics": False},
            # True homozygous 10/10 on 10/10 stays OK with t=0.
            {"locus_id": "1-20-30-CAG", "eh": 10.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 0, "has_own_quality_metrics": True},
            {"locus_id": "1-20-30-CAG", "eh": 10.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 1, "has_own_quality_metrics": False},
            # Missed contraction 20/20 on true 10/20 stays TOO_LONG targeting 10.
            {"locus_id": "1-40-50-CAG", "eh": 20.0, "true": 10.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 0, "has_own_quality_metrics": True},
            {"locus_id": "1-40-50-CAG", "eh": 20.0, "true": 20.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 1, "has_own_quality_metrics": False},
            # Tie-break when both fail with equal |log(eh/true)| (10 vs 5 and 20): prefer TOO_SHORT (20).
            {"locus_id": "1-60-70-CAG", "eh": 10.0, "true": 5.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 0, "has_own_quality_metrics": True},
            {"locus_id": "1-60-70-CAG", "eh": 10.0, "true": 20.0,
             "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 10,
             "allele_rank": 1, "has_own_quality_metrics": False},
        ])
        kept, drops = dataset.label_and_filter(df)
        self.assertEqual(drops["no_own_quality_metrics"], 4)
        by_id = kept.set_index("locus_id")
        self.assertEqual(by_id.loc["1-9-10-CAG", "dir_code"], features.TOO_SHORT)
        self.assertEqual(by_id.loc["1-9-10-CAG", "true"], 50.0)
        self.assertAlmostEqual(by_id.loc["1-9-10-CAG", "t"], np.log(10.0 / 50.0))
        self.assertEqual(by_id.loc["1-20-30-CAG", "dir_code"], features.OK)
        self.assertEqual(by_id.loc["1-20-30-CAG", "true"], 10.0)
        self.assertEqual(by_id.loc["1-40-50-CAG", "dir_code"], features.TOO_LONG)
        self.assertEqual(by_id.loc["1-40-50-CAG", "true"], 10.0)
        self.assertEqual(by_id.loc["1-60-70-CAG", "dir_code"], features.TOO_SHORT)
        self.assertEqual(by_id.loc["1-60-70-CAG", "true"], 20.0)

    def test_keeps_both_copies_when_each_has_its_own_metrics(self):
        kept, _ = dataset.label_and_filter(self._hom_pair([True, True]))
        self.assertEqual(list(kept["allele_rank"]), [0, 1])

    def test_parquet_without_the_column_is_left_alone(self):
        # A parquet predating the column must not be half-filtered; the freshness guards catch it.
        old = self._hom_pair([True, False]).drop(columns=["has_own_quality_metrics"])
        kept, drops = dataset.label_and_filter(old)
        self.assertEqual(drops["no_own_quality_metrics"], 0)
        self.assertEqual(len(kept), 2)

    def test_drops_rows_whose_truth_the_short_reads_contradict_only_when_asked(self):
        df = self._hom_pair([True, True])
        df[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN] = [True, False]
        kept, drops = dataset.label_and_filter(df)
        self.assertEqual((len(kept), drops["truth_contradicted_by_short_reads"]), (2, 0))
        kept, drops = dataset.label_and_filter(df, drop_truth_contradicted_by_short_reads=True)
        self.assertEqual(drops["truth_contradicted_by_short_reads"], 1)
        self.assertEqual(list(kept["allele_rank"]), [1])
        # A frame without the column loses nothing; callers that require the check verify the column first.
        kept, drops = dataset.label_and_filter(self._hom_pair([True, True]), drop_truth_contradicted_by_short_reads=True)
        self.assertEqual((len(kept), drops["truth_contradicted_by_short_reads"]), (2, 0))


class SampleWithNoVariantTruthLocusTest(unittest.TestCase):
    """``allow_sample_with_no_variant_truth_loci``: a truth file whose every locus is hom-ref, which happens for a
    matched control of the simulated expansions when its person carries the reference allele at all of its loci."""

    EMPTY_TRUTH_DF = pd.DataFrame({"LocusId": [], "allele_rank": [], "true": [], "purity": []})
    TRUTH_BY_LOCUS = {"1-5-6-A": (4.0, True, 1.0, 1.0)}

    def _run(self, hash_fraction, allow, truth_df=None):
        rows = [KeepHomRefLociTest._row("chr1-5-6-A", 0, 4.0), KeepHomRefLociTest._row("chr1-5-6-A", 1, 4.0)]
        truth_df = self.EMPTY_TRUTH_DF if truth_df is None else truth_df
        with mock.patch.object(dataset.eh_json, "extract_rows", side_effect=extract_rows_through_locus_filter(rows)), \
             mock.patch.object(dataset.eh_json, "typical_read_length_in_file", return_value=150), \
             mock.patch.object(dataset, "_load_truth_from_genotypes_tsv",
                               return_value=(truth_df, {"1-5-6-A"}, self.TRUTH_BY_LOCUS)), \
             mock.patch.object(dataset, "_locus_hash_fraction", return_value=hash_fraction), \
             mock.patch.object(dataset, "_assert_catalog_agreement"):
            return dataset.extract_rows_and_join_truth(
                ["a.json.gz"], "t.tsv.gz", "t.bed.gz", "HG00408_spiked_200015", "unit", keep_hom_ref_loci=True,
                allow_sample_with_no_variant_truth_loci=allow)

    def test_raises_unless_the_sample_is_allowed_to_have_none(self):
        with self.assertRaises(RuntimeError):
            self._run(0.01, allow=False)

    def test_allowing_it_still_raises_when_the_truth_lists_a_variant_locus_the_json_lacks(self):
        # The option is only about a truth with no variant locus at all. A truth that lists one the JSON has no row
        # for means the two disagree on LocusIds, which must still raise.
        truth_of_another_locus = pd.DataFrame({"LocusId": ["1-9-9-A"], "allele_rank": [0], "true": [30.0],
                                               "purity": [1.0]})
        with self.assertRaises(RuntimeError):
            self._run(0.01, allow=True, truth_df=truth_of_another_locus)

    def test_allowed_returns_the_kept_hom_ref_rows_with_the_columns_the_truth_join_adds(self):
        merged = self._run(0.01, allow=True)  # below the quick branch's keep rate for this size, so it is kept
        self.assertEqual(list(merged["locus_id"]), ["1-5-6-A", "1-5-6-A"])
        self.assertEqual(list(merged["true"]), [4.0, 4.0])
        self.assertEqual(list(merged["purity"]), [1.0, 1.0])
        self.assertEqual(list(merged["variant_locus"]), [False, False])

    def test_allowed_returns_nothing_when_no_hom_ref_locus_is_sampled(self):
        self.assertTrue(self._run(0.99, allow=True).empty)


class KeepHomRefLociTest(unittest.TestCase):
    """``extract_rows_and_join_truth(..., keep_hom_ref_loci=True)`` and its helpers."""

    TRUTH_DF = ExtractRowsAndJoinTruthTest.TRUTH_DF
    TRUTH_BY_LOCUS = {"1-1-2-A": (8.0, False, 1.0, 1.0), "1-5-6-A": (4.0, True, 1.0, 1.0),
                      "1-7-8-A": (6.0, True, 0.9, 0.9)}

    @staticmethod
    def _row(locus_id, rank, eh, branch="quick", motif_size=3):
        return {"locus_id": locus_id, "allele_rank": rank, "eh": eh, "motif_size": motif_size,
                "genotyping_branch": branch}

    def _run(self, rows, hash_fractions, keep_hom_ref_loci=True, row_sample_id="HG002_10x"):
        individuals = []

        def hash_fraction(locus, individual):
            individuals.append(individual)
            return hash_fractions[locus]

        with mock.patch.object(dataset.eh_json, "extract_rows", side_effect=extract_rows_through_locus_filter(rows)), \
             mock.patch.object(dataset.eh_json, "typical_read_length_in_file", return_value=150), \
             mock.patch.object(dataset, "_load_truth_from_genotypes_tsv",
                               return_value=(self.TRUTH_DF, {"1-1-2-A", "1-5-6-A", "1-7-8-A"},
                                             self.TRUTH_BY_LOCUS if keep_hom_ref_loci else None)) as load_truth, \
             mock.patch.object(dataset, "_locus_hash_fraction", side_effect=hash_fraction), \
             mock.patch.object(dataset, "_assert_catalog_agreement"):
            merged = dataset.extract_rows_and_join_truth(["a.json.gz"], "t.tsv.gz", "t.bed.gz", row_sample_id,
                                                         "unit", keep_hom_ref_loci=keep_hom_ref_loci)
            self.assertEqual(load_truth.call_args.kwargs["build_truth_by_locus"], keep_hom_ref_loci)
            # Loci are sampled per individual: HG002_10x's coverage suffix is dropped.
            self.assertEqual(set(individuals), {"HG002"} if individuals else set())
            return merged

    def test_keeps_sampled_hom_ref_loci_whole_with_their_truth(self):
        rows = [self._row("chr1-1-2-A", 0, 10.0), self._row("chr1-1-2-A", 1, 20.0),   # variant locus
                self._row("chr1-5-6-A", 0, 4.0), self._row("chr1-5-6-A", 1, 4.0),     # hom-ref, sampled
                self._row("chr1-7-8-A", 0, 6.0), self._row("chr1-7-8-A", 1, 6.0),     # hom-ref, not sampled
                self._row("chr1-9-9-A", 0, 5.0)]                                       # no truth
        merged = self._run(rows, {"1-1-2-A": 0.5, "1-5-6-A": 0.01, "1-7-8-A": 0.99})
        self.assertEqual(list(merged["locus_id"]), ["1-1-2-A", "1-1-2-A", "1-5-6-A", "1-5-6-A"])
        self.assertEqual(list(merged["true"]), [9.0, 21.0, 4.0, 4.0])
        self.assertEqual(list(merged["purity"]), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(list(merged["variant_locus"]), [True, True, False, False])
        self.assertEqual(list(merged["truth_reference_repeats"]), [8.0, 8.0, 4.0, 4.0])
        # 20 repeats x 3 bp = 60 bp puts the variant locus in the 60-100 bp bin (rate 0.5); the hom-ref locus
        # (12 bp calls) is in the lowest bin (0.02).
        self.assertEqual(list(merged["all_loci_keep_probability"]), [0.5, 0.5, 0.02, 0.02])
        self.assertEqual(list(merged["in_all_loci_pool"]), [False, False, True, True])
        self.assertEqual(list(merged["all_loci_representative"]), [False, False, True, True])
        self.assertEqual(merged.attrs, {dataset.EXTRACTION_VERSION_ATTR: dataset.EXTRACTION_VERSION,
                                        dataset.HOM_REF_LOCI_SAMPLING_ATTR: dataset.HOM_REF_LOCI_SAMPLING})

    def test_default_extraction_is_unchanged(self):
        rows = [self._row("chr1-1-2-A", 0, 10.0), self._row("chr1-1-2-A", 1, 20.0),
                self._row("chr1-5-6-A", 0, 4.0)]
        merged = self._run(rows, {}, keep_hom_ref_loci=False)
        self.assertEqual(list(merged["locus_id"]), ["1-1-2-A", "1-1-2-A"])
        self.assertNotIn("variant_locus", merged.columns)
        self.assertEqual(merged.attrs, {dataset.EXTRACTION_VERSION_ATTR: dataset.EXTRACTION_VERSION})

    def test_keep_rates_follow_the_called_size_and_the_branch(self):
        rates = dataset._locus_keep_and_representative_rates
        quick = dataset.HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN[dataset.eh_json.BRANCH_QUICK]
        self.assertEqual(rates([self._row("x", 0, 5.0)]), (quick[0], quick[0]))           # 15 bp
        self.assertEqual(rates([self._row("x", 0, 5.0), self._row("x", 1, 40.0)]),
                         (quick[4], quick[0]))                                            # 120 bp allele wins
        self.assertEqual(rates([self._row("x", 0, None), self._row("x", 1, None)]), (0.0, 0.0))  # no-call locus
        self.assertEqual(rates([self._row("x", 0, None, branch=dataset.eh_json.BRANCH_FULL)]), (0.0, 0.0))
        self.assertEqual(rates([self._row("x", 0, 5.0, branch=dataset.eh_json.BRANCH_FULL)]), (1.0, 1.0))
        for branch_rates in dataset.HOM_REF_KEEP_RATE_BY_CALLED_SIZE_BIN.values():
            self.assertEqual(list(branch_rates), sorted(branch_rates))  # the lowest bin's rate is the lowest

    def test_locus_hash_fraction_is_fixed_in_range_and_differs_between_individuals(self):
        loci = ["1-%d-%d-CAG" % (i, i + 30) for i in range(1000)]
        values = [dataset._locus_hash_fraction(locus, "HG002") for locus in loci]
        self.assertEqual(values[:3], [dataset._locus_hash_fraction(locus, "HG002") for locus in loci[:3]])
        self.assertTrue(all(0.0 <= v < 1.0 for v in values))
        self.assertAlmostEqual(np.mean(values), 0.5, delta=0.05)
        other = [dataset._locus_hash_fraction(locus, "HG00738") for locus in loci]
        kept_by_both = sum(a < 0.1 and b < 0.1 for a, b in zip(values, other))
        self.assertLess(kept_by_both, 30)  # about 10 expected for independent 10% samples of 1,000 loci

    def test_locus_hash_fraction_samples_independently_for_equal_length_names_and_locus_ids(self):
        loci = ["1-%09d-%09d-CAG" % (1000 * i, 1000 * i + 30) for i in range(20000)]
        kept = {individual: np.array([dataset._locus_hash_fraction(locus, individual) < 0.02 for locus in loci])
                for individual in ("NA18906", "HG02841", "HG00738", "HG03492")}
        for a, b in itertools.combinations(kept, 2):
            # 8 expected for independent 2% samples of 20,000 loci (a CRC32 of the same keys gives NA18906 and HG02841 168, the rest 0).
            self.assertTrue(8 / 3 < (kept[a] & kept[b]).sum() < 8 * 3, (a, b, (kept[a] & kept[b]).sum()))

    def test_no_call_loci_are_left_out_of_the_all_loci_sample(self):
        rows = [self._row("chr1-1-2-A", 0, None, branch="full"), self._row("chr1-1-2-A", 1, None, branch="full"),
                self._row("chr1-5-6-A", 0, None, branch="full"), self._row("chr1-5-6-A", 1, None, branch="full")]
        merged = self._run(rows, {"1-1-2-A": 0.0, "1-5-6-A": 0.0})
        # The variant no-call locus stays for the variant-only views; the hom-ref one is not kept.
        self.assertEqual(list(merged["locus_id"]), ["1-1-2-A", "1-1-2-A"])
        self.assertEqual(list(merged["all_loci_keep_probability"]), [0.0, 0.0])
        self.assertFalse(merged["in_all_loci_pool"].any() or merged["all_loci_representative"].any())

    def test_keep_hom_ref_loci_needs_a_sample_id(self):
        with self.assertRaises(ValueError):
            self._run([self._row("chr1-1-2-A", 0, 10.0)], {"1-1-2-A": 0.5}, row_sample_id=None)

    def test_real_eh_json_and_truth_files_keep_the_right_loci_and_check_every_json_locus(self):
        # Nothing on the extraction path is mocked but the hash (to pick which hom-ref locus is sampled) and the
        # catalog-agreement check (to see what it is given), so the locus filter decides what gets parsed.
        def locus(locus_id, genotype, quick):
            return dict(eh_json_tests._locus(genotype, quick=quick), LocusId=locus_id, ReadLength=150)

        with tempfile.TemporaryDirectory() as d:
            json_path = os.path.join(d, "S.json.gz")
            with gzip.open(json_path, "wt") as f:
                json.dump({"SampleParameters": {"SampleId": "S"}, "LocusResults": {
                    "a": locus("chr1-10-40-CAG", "20/97", quick=False),   # variant
                    "b": locus("chr1-100-112-CAG", "4/4", quick=True),    # hom-ref, sampled
                    "c": locus("chr1-200-212-CAG", "4/4", quick=True),    # hom-ref, not sampled
                    "d": locus("chr1-300-312-CAG", "4/4", quick=True)}}, f)  # not in the truth
            tsv_path = os.path.join(d, "truth.tsv.gz")
            bed_path = _write_truth_tsv_and_bed(tsv_path, [
                dict(LocusId=locus_id, Chrom="chr1", NumRepeatsInReference=ref, NumRepeatsShortAllele=short,
                     NumRepeatsLongAllele=long_, RepeatPurityShortAllele=short_purity,
                     RepeatPurityLongAllele=long_purity)
                for locus_id, ref, short, long_, short_purity, long_purity in (
                    ("1-10-40-CAG", 10, 20, 97, 1.0, 1.0), ("1-100-112-CAG", 4, 4, 4, 0.9, 0.8),
                    ("1-200-212-CAG", 4, 4, 4, 1.0, 1.0))])
            fractions = {"1-10-40-CAG": 0.5, "1-100-112-CAG": 0.01, "1-200-212-CAG": 0.99}
            with mock.patch.object(dataset, "_locus_hash_fraction", side_effect=lambda lid, ind: fractions[lid]), \
                 mock.patch.object(dataset, "_assert_catalog_agreement") as check:
                merged = dataset.extract_rows_and_join_truth([json_path], tsv_path, bed_path, "HG002_10x", "unit",
                                                             keep_hom_ref_loci=True)
        self.assertEqual(list(merged["locus_id"]), ["1-10-40-CAG", "1-10-40-CAG", "1-100-112-CAG", "1-100-112-CAG"])
        self.assertEqual(list(merged["true"]), [20.0, 97.0, 4.0, 4.0])
        # Each hom-ref allele gets its own allele's purity, though both have the reference count.
        self.assertEqual(list(merged["purity"]), [1.0, 1.0, 0.9, 0.8])
        self.assertEqual(list(merged["variant_locus"]), [True, True, False, False])
        json_locus_ids, truth_locus_ids = check.call_args.args[:2]
        self.assertEqual(json_locus_ids, {"1-10-40-CAG", "1-100-112-CAG", "1-200-212-CAG", "1-300-312-CAG"})
        self.assertEqual(truth_locus_ids, {"1-10-40-CAG", "1-100-112-CAG", "1-200-212-CAG"})

    def test_truth_by_locus_covers_only_truth_loci(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "truth.tsv.gz")
            _write_truth_tsv_and_bed(path, [
                {"LocusId": "chr1-1-2-A", "Chrom": "chr1", "NumRepeatsInReference": 5,      # hom-ref
                 "NumRepeatsShortAllele": 5, "NumRepeatsLongAllele": 5,
                 "RepeatPurityShortAllele": 0.9, "RepeatPurityLongAllele": 0.8},
                {"LocusId": "1-3-4-A", "Chrom": "chr1", "NumRepeatsInReference": 5,         # variant
                 "NumRepeatsShortAllele": 5, "NumRepeatsLongAllele": 9,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0},
                {"LocusId": "1-2000-2001-A", "Chrom": "chr1", "NumRepeatsInReference": 2,   # outside the BED
                 "NumRepeatsShortAllele": 2, "NumRepeatsLongAllele": 2,
                 "RepeatPurityShortAllele": 1.0, "RepeatPurityLongAllele": 1.0},
            ])
            out = dataset._load_truth_from_genotypes_tsv(path, path + ".bed", build_truth_by_locus=True)[2]
            self.assertIsNone(dataset._load_truth_from_genotypes_tsv(path, path + ".bed")[2])
        self.assertEqual(out, {"1-1-2-A": (5.0, True, 0.9, 0.8), "1-3-4-A": (5.0, False, 1.0, 1.0)})

    def test_variant_only_readers_and_rebuild_check(self):
        df = pd.DataFrame({"eh": [1.0, 2.0, 3.0], "variant_locus": [True, False, True]})
        self.assertEqual(list(dataset.variant_locus_rows(df)["eh"]), [1.0, 3.0])
        old = df.drop(columns=["variant_locus"])
        self.assertIs(dataset.variant_locus_rows(old), old)
        with tempfile.TemporaryDirectory() as d:
            with_columns, without_columns = os.path.join(d, "a.parquet"), os.path.join(d, "b.parquet")
            df.to_parquet(with_columns)
            old.to_parquet(without_columns)
            self.assertTrue(dataset.lacks_all_loci_columns(without_columns, keep_hom_ref_loci=True))
            self.assertFalse(dataset.lacks_all_loci_columns(with_columns, keep_hom_ref_loci=True))
            self.assertFalse(dataset.lacks_all_loci_columns(without_columns, keep_hom_ref_loci=False))
            self.assertFalse(dataset.lacks_all_loci_columns(os.path.join(d, "missing.parquet"), True))

    def test_an_all_loci_build_or_assembly_needs_the_hom_ref_loci_of_the_current_hash(self):
        df = pd.DataFrame({"locus_id": ["1-1-2-A", "1-3-4-A"], "variant_locus": [True, False], "sample_id": ["S", "S"]})
        with tempfile.TemporaryDirectory() as d:
            current, unrecorded, other_hash, without_columns = (
                os.path.join(d, "%s.parquet" % name) for name in ("current", "unrecorded", "other_hash",
                                                                  "without_columns"))
            df.to_parquet(unrecorded, index=False)
            df.drop(columns=["variant_locus"]).to_parquet(without_columns, index=False)
            df.attrs[dataset.HOM_REF_LOCI_SAMPLING_ATTR] = "crc32"
            df.to_parquet(other_hash, index=False)
            # Written as the builders write a table from extract_rows_and_join_truth: after dropping sample_id.
            df.attrs[dataset.HOM_REF_LOCI_SAMPLING_ATTR] = dataset.HOM_REF_LOCI_SAMPLING
            df.drop(columns=["sample_id"]).to_parquet(current, index=False)
            self.assertFalse(dataset.lacks_current_all_loci_sample(current, keep_hom_ref_loci=True))
            # Marking rewrites the parquet and keeps what it records.
            check_truth_genotypes_against_short_reads.write_truth_contradicted_column(
                current, {"1-1-2-A"}, {"judging_rule": "r"})
            self.assertFalse(dataset.lacks_current_all_loci_sample(current, keep_hom_ref_loci=True))
            for path in (unrecorded, other_hash, without_columns):
                self.assertTrue(dataset.lacks_current_all_loci_sample(path, keep_hom_ref_loci=True), path)
                # A variant-only build keeps using it.
                self.assertFalse(dataset.lacks_current_all_loci_sample(path, keep_hom_ref_loci=False), path)
            self.assertFalse(dataset.lacks_current_all_loci_sample(os.path.join(d, "missing.parquet"), True))

    def test_an_all_loci_build_rebuilds_a_parquet_sampled_by_another_hash(self):
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "HG002_10x.parquet")
            pd.DataFrame({"eh": [1.0], "variant_locus": [False]}).to_parquet(out_path, index=False)
            with mock.patch.object(dataset, "_list_json_inputs", return_value=[]), \
                 mock.patch.object(dataset, "_truth_sources", return_value=[]), \
                 mock.patch.object(dataset, "_check_freshness"), \
                 mock.patch.object(dataset, "_parquet_reusable", return_value=True) as reusable:
                for keep_hom_ref_loci in (True, False):
                    dataset.build_per_source_parquet(out_path, "HG002", "HG002_10x", "HG002_10x", "HG002 10x", d, d,
                                                     False, keep_hom_ref_loci)
            # The force argument: only the all-loci build must rebuild it.
            self.assertEqual([c.args[2] for c in reusable.call_args_list], [True, False])


class LocalMd5Test(unittest.TestCase):
    def test_matches_hashlib_base64(self):
        import base64
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.bin")
            with open(path, "wb") as f:
                f.write(b"some file content")
            expected = base64.b64encode(hashlib.md5(b"some file content").digest()).decode()
            self.assertEqual(dataset._local_md5(path), expected)


class GcsStatTest(unittest.TestCase):
    def test_parses_hash_and_prefers_update_over_creation(self):
        import email.utils
        stdout = ("gs://x/y:\n    Creation time:    Wed, 02 Jul 2026 10:00:00 GMT\n"
                  "    Update time:      Wed, 02 Jul 2026 22:46:00 GMT\n"
                  "    Hash (md5):          abcd1234==\n")
        with mock.patch.object(dataset.subprocess, "run", return_value=SimpleNamespace(stdout=stdout, returncode=0, stderr="")) as run:
            md5, mtime = dataset._gcs_stat("gs://x/y")
        self.assertEqual(md5, "abcd1234==")
        self.assertAlmostEqual(
            mtime, email.utils.parsedate_to_datetime("Wed, 02 Jul 2026 22:46:00 GMT").timestamp())
        self.assertEqual(run.call_count, 1)  # both signals from ONE stat, not two

    def test_falls_back_to_creation_time(self):
        import email.utils
        stdout = "gs://x/y:\n    Creation time:    Wed, 02 Jul 2026 10:00:00 GMT\n"
        with mock.patch.object(dataset.subprocess, "run", return_value=SimpleNamespace(stdout=stdout, returncode=0, stderr="")):
            _, mtime = dataset._gcs_stat("gs://x/y")
        self.assertAlmostEqual(
            mtime, email.utils.parsedate_to_datetime("Wed, 02 Jul 2026 10:00:00 GMT").timestamp())

    def test_failed_stat_returns_none_and_warns(self):
        # (None, None) reads as "unchanged" downstream, which is the right default (an unreachable
        # bucket must not delete local data) but silent -- so the failure has to be announced.
        failed = SimpleNamespace(stdout="", returncode=1, stderr="AccessDeniedException: 403\n")
        with mock.patch.object(dataset.subprocess, "run", return_value=failed), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(dataset._gcs_stat("gs://x/y"), (None, None))
        self.assertIn("WARNING: `gsutil stat gs://x/y` failed", out.getvalue())
        self.assertIn("AccessDeniedException: 403", out.getvalue())

    def test_missing_lines_return_none(self):
        with mock.patch.object(dataset.subprocess, "run", return_value=SimpleNamespace(stdout="nope\n", returncode=0, stderr="")):
            self.assertEqual(dataset._gcs_stat("gs://x/y"), (None, None))


class Bw2HeadShaTest(unittest.TestCase):
    def test_missing_checkout_returns_none(self):
        with mock.patch.object(dataset.os.path, "isdir", return_value=False):
            self.assertIsNone(dataset._bw2_head_sha())

    def test_returns_stripped_sha(self):
        with mock.patch.object(dataset.os.path, "isdir", return_value=True), \
             mock.patch.object(dataset.subprocess, "run",
                               return_value=SimpleNamespace(stdout="abc1234\n", returncode=0)):
            self.assertEqual(dataset._bw2_head_sha(), "abc1234")

    def test_nonzero_returncode_returns_none(self):
        with mock.patch.object(dataset.os.path, "isdir", return_value=True), \
             mock.patch.object(dataset.subprocess, "run",
                               return_value=SimpleNamespace(stdout="", returncode=1)):
            self.assertIsNone(dataset._bw2_head_sha())


class JsonEhVersionTest(unittest.TestCase):
    def test_plain_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as f:
                json.dump({"SampleParameters": {"Version": "deadbeef"}}, f)
            self.assertEqual(dataset._json_eh_version(path), "deadbeef")

    def test_gzip_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json.gz")
            with gzip.open(path, "wt") as f:
                json.dump({"SampleParameters": {"Version": "deadbeef"}}, f)
            self.assertEqual(dataset._json_eh_version(path), "deadbeef")

    def test_missing_version_is_none(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as f:
                json.dump({"SampleParameters": {}}, f)
            self.assertIsNone(dataset._json_eh_version(path))


class ListJsonInputsTest(unittest.TestCase):
    def test_prefers_combined_over_shards(self):
        stdout = ("gs://x/json/a.shard000_of_002.json.gz gs://x/json/a.shard001_of_002.json.gz "
                  "gs://x/json/a.json.gz")
        with mock.patch.object(dataset.subprocess, "run", return_value=SimpleNamespace(stdout=stdout, returncode=0, stderr="")):
            self.assertEqual(dataset._list_json_inputs("S"), ["gs://x/json/a.json.gz"])

    def test_lists_under_the_given_run_or_else_eh_results_root(self):
        result = SimpleNamespace(stdout="gs://x/json/a.json.gz", returncode=0, stderr="")
        with mock.patch.object(dataset.subprocess, "run", return_value=result) as run:
            dataset._list_json_inputs("S", "gs://other/run")
            dataset._list_json_inputs("S")
        self.assertEqual([c.args[0][-1] for c in run.call_args_list],
                         ["gs://other/run/S/json/", "%s/S/json/" % dataset.EH_RESULTS_ROOT])

    def test_falls_back_to_shards(self):
        stdout = "gs://x/json/a.shard000_of_002.json.gz gs://x/json/a.shard001_of_002.json.gz"
        with mock.patch.object(dataset.subprocess, "run", return_value=SimpleNamespace(stdout=stdout, returncode=0, stderr="")):
            self.assertEqual(dataset._list_json_inputs("S"),
                             ["gs://x/json/a.shard000_of_002.json.gz", "gs://x/json/a.shard001_of_002.json.gz"])


class DownloadTest(unittest.TestCase):
    def test_skips_download_when_already_present(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "a.json.gz"), "w").close()
            with mock.patch.object(dataset.subprocess, "run", side_effect=AssertionError("should not be called")):
                out = dataset._download(["gs://x/a.json.gz"], d)
            self.assertEqual(out, [os.path.join(d, "a.json.gz")])

    def test_raises_after_exhausting_retries(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(dataset.subprocess, "run", return_value=None):
                with self.assertRaises(RuntimeError):
                    dataset._download(["gs://x/missing.json.gz"], d)


class CheckFreshnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.local = os.path.join(self.tmp.name, "a.json")
        with open(self.local, "w") as f:
            json.dump({"SampleParameters": {}}, f)
        self.lm = os.path.getmtime(self.local)

    def test_no_local_file_skips_entirely(self):
        with mock.patch.object(dataset, "_gcs_stat", side_effect=AssertionError("should not be called")):
            n = dataset._check_freshness("d", [("json shard", "gs://r", "/nonexistent/path")])
        self.assertEqual(n, 0)

    def test_up_to_date_is_a_no_op(self):
        # md5 matches AND the bucket is not newer than the local file -> keep it, nothing removed.
        with mock.patch.object(dataset, "_gcs_stat", return_value=("samehash", self.lm - 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="samehash"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
            n = dataset._check_freshness("d", [("json shard", "gs://r", self.local)])
        self.assertEqual(n, 0)
        self.assertTrue(os.path.exists(self.local))

    def test_md5_mismatch_deletes_for_redownload(self):
        with mock.patch.object(dataset, "_gcs_stat", return_value=("new", self.lm - 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="old"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
            n = dataset._check_freshness("d", [("json shard", "gs://r", self.local)])
        self.assertEqual(n, 1)
        self.assertFalse(os.path.exists(self.local))  # deleted so _download re-fetches

    def test_bucket_newer_mtime_deletes_for_redownload(self):
        with mock.patch.object(dataset, "_gcs_stat", return_value=("samehash", self.lm + 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="samehash"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
            n = dataset._check_freshness("d", [("json shard", "gs://r", self.local)])
        self.assertEqual(n, 1)
        self.assertFalse(os.path.exists(self.local))

    def test_eh_build_staleness_refuses_for_kept_json(self):
        # up-to-date content but produced by an older EH build -> hard refusal (can't fix by redownload).
        with mock.patch.object(dataset, "_gcs_stat", return_value=("samehash", self.lm - 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="samehash"), \
             mock.patch.object(dataset, "_json_eh_version", return_value="old_sha"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="new_sha"), \
             mock.patch.object(dataset, "_eh_build_is_current", return_value=False):
            with self.assertRaises(SystemExit):
                dataset._check_freshness("d", [("json shard", "gs://r", self.local)])

    def test_eh_build_staleness_ignored_for_non_json_labels(self):
        with mock.patch.object(dataset, "_gcs_stat", return_value=("samehash", self.lm - 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="samehash"), \
             mock.patch.object(dataset, "_json_eh_version", return_value="old_sha"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="new_sha"):
            n = dataset._check_freshness("d", [("truth-genotypes TSV", "gs://r", self.local)])
        self.assertEqual(n, 0)  # build check only applies to json-labeled sources

    def test_cache_stale_json_is_redownloaded_without_build_refusal(self):
        # A json that is BOTH bucket-newer AND from an older build is re-downloaded (not refused): the
        # fresh copy replaces it, so its stale build sha is not judged here.
        with mock.patch.object(dataset, "_gcs_stat", return_value=("samehash", self.lm + 100)), \
             mock.patch.object(dataset, "_local_md5", return_value="samehash"), \
             mock.patch.object(dataset, "_json_eh_version", return_value="old_sha"), \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="new_sha"):
            n = dataset._check_freshness("d", [("json shard", "gs://r", self.local)])
        self.assertEqual(n, 1)
        self.assertFalse(os.path.exists(self.local))


class BuildComboTest(unittest.TestCase):
    def test_cache_hit_skips_download(self):
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "sub", "HG002_10x.parquet")
            os.makedirs(os.path.dirname(out_path))
            # Upstream local sources must exist and be OLDER than the parquet for it to be reused.
            dl_dir = os.path.join(d, "sub", "_downloads", "HG002_10x")
            gt_dir = os.path.join(d, "sub", "_downloads", "HG002")
            os.makedirs(dl_dir)
            os.makedirs(gt_dir)
            json_local = os.path.join(dl_dir, "a.json.gz")
            tsv_local = os.path.join(gt_dir, "HG002.tandem_repeat_genotypes.tsv.gz")
            open(json_local, "w").close()
            open(tsv_local, "w").close()
            open(os.path.join(gt_dir, "HG002.dip.bed.gz"), "w").close()  # basename from high_confidence_beds.tsv
            write_contract_parquet(out_path, n_rows=3)
            newer = max(os.path.getmtime(json_local), os.path.getmtime(tsv_local)) + 100
            os.utime(out_path, (newer, newer))
            with mock.patch.object(dataset, "_list_json_inputs", return_value=["gs://x/a.json.gz"]), \
                 mock.patch.object(dataset, "_check_freshness", return_value=0), \
                 mock.patch.object(dataset, "_download", side_effect=AssertionError("should not download")):
                n = dataset.build_combo("sub", "HG002", "10x", "HG002_10x", d, force=False)
            self.assertEqual(n, 3)

    def test_fresh_build_joins_and_writes_parquet(self):
        fake_rows = [
            {"locus_id": "1-1-2-A", "allele_rank": 0, "eh": 10.0, "genotyping_branch": "quick",
             "sample_id": "HG002_10x"},
            {"locus_id": "1-1-2-A", "allele_rank": 1, "eh": 20.0, "genotyping_branch": "quick",
             "sample_id": "HG002_10x"},
            {"locus_id": "2-1-2-A", "allele_rank": 0, "eh": 5.0, "genotyping_branch": "full",
             "sample_id": "HG002_10x"},
        ]
        fake_tsv_df = pd.DataFrame({
            "LocusId": ["1-1-2-A", "1-1-2-A", "2-1-2-A"], "allele_rank": [0, 1, 0],
            "true": [9.0, 21.0, 5.0], "purity": [1.0, 1.0, 1.0]})
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(dataset, "_list_json_inputs", return_value=["gs://x/a.json.gz"]), \
                 mock.patch.object(dataset, "_download",
                                   side_effect=lambda remote, dest: [os.path.join(dest, os.path.basename(p))
                                                                     for p in remote]), \
                 mock.patch.object(dataset, "assert_eh_build_matches"), \
                 mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)), \
                 mock.patch.object(dataset, "_json_eh_version", return_value="b1fbc23"), \
                 mock.patch.object(dataset.eh_json, "typical_read_length_in_file", return_value=150), \
                 mock.patch.object(dataset.eh_json, "extract_rows",
                                   side_effect=extract_rows_through_locus_filter(fake_rows)), \
                 mock.patch.object(dataset, "_load_truth_from_genotypes_tsv",
                                   return_value=(fake_tsv_df, {"1-1-2-A", "2-1-2-A"}, None)):
                n = dataset.build_combo("sub", "HG002", "10x", "HG002_10x", d, force=True)
            self.assertEqual(n, 3)
            out_path = os.path.join(d, "sub", "HG002_10x.parquet")
            merged = pd.read_parquet(out_path)
            self.assertNotIn("sample_id", merged.columns)
            # Float columns stay float64: the C++ scorer feeds the model full doubles, so the
            # training data must not be quantized (see features.build_matrix).
            self.assertEqual(merged["true"].dtype, np.float64)
            row = merged[(merged["locus_id"] == "1-1-2-A") & (merged["allele_rank"] == 1)].iloc[0]
            self.assertEqual(row["true"], 21.0)

    def test_refuses_to_replace_a_parquet_built_with_the_handoff_fix_or_from_another_eh_run(self):
        # A build here extracts EH_RESULTS_ROOT's JSONs, so it would replace such a parquet (and its truth marks).
        other_run_json = "gs://bucket/other_run/HG002_10x/json/a.json.gz"
        current_run_json = "%s/HG002_10x/json/a.json.gz" % dataset.EH_RESULTS_ROOT
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_10x.parquet")
            os.makedirs(os.path.dirname(out_path))
            write_contract_parquet(out_path)
            for record, head, expected_command in (
                    ({"eh_build_by_json": {current_run_json: "e90307c"}, "homopolymer_handoff_fix": {}}, None,
                     "build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly"),
                    ({"eh_build_by_json": {other_run_json: "b1fbc23"}}, None,
                     "--eh-results-root gs://bucket/other_run"),
                    # EH_RESULTS_ROOT's JSONs, with or without a build that no longer counts as current: built here.
                    ({"eh_build_by_json": {current_run_json: "e90307c"}}, None, None),
                    ({"eh_build_by_json": {current_run_json: "e90307c"}}, "c0ffee1", None)):
                with open(dataset._sources_record_path(out_path), "w") as f:
                    json.dump(dict(record, cloud_versions={}), f)
                # A build here starts by listing the sources, which the refusal comes before.
                with self.subTest(record=record, head=head), \
                        mock.patch.object(dataset, "_bw2_head_sha", return_value=head), \
                        mock.patch.object(dataset, "_eh_build_is_current", return_value=False), \
                        mock.patch.object(dataset, "_list_json_inputs",
                                          side_effect=AssertionError("listed the sources")), \
                        self.assertRaises(SystemExit if expected_command else AssertionError) as raised:
                    dataset.build_per_source_parquet(out_path, "HG002", "HG002_10x", "HG002_10x", "HG002 10x", d, d,
                                                     True, False)
                if expected_command:
                    self.assertIn(expected_command, str(raised.exception))
            self.assertEqual(len(pd.read_parquet(out_path)), 1)


class SourcesRecordTest(unittest.TestCase):
    """A parquet whose downloads were deleted after the build is reused only while the cloud sources
    still match the versions recorded when it was built, and its EH build still counts as current."""

    def _built_parquet_without_downloads(self, d, cloud_version=("md5", 1.0)):
        out_path = os.path.join(d, "S.parquet")
        local = os.path.join(d, "_downloads", "a.json.gz")
        os.makedirs(os.path.dirname(local))
        open(local, "w").close()
        write_contract_parquet(out_path, n_rows=2)
        sources = [("json shard 0", "gs://x/a.json.gz", local)]
        with mock.patch.object(dataset, "_json_eh_version", return_value="b1fbc23"):
            dataset._record_sources_and_remove_downloads(
                out_path, sources, {"gs://x/a.json.gz": list(cloud_version)})
        return out_path, local, sources

    def test_record_written_and_downloads_removed(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, local, _ = self._built_parquet_without_downloads(d)
            self.assertFalse(os.path.exists(local))
            with open(dataset._sources_record_path(out_path)) as f:
                self.assertEqual(json.load(f), {"cloud_versions": {"gs://x/a.json.gz": ["md5", 1.0]},
                                                "eh_build_by_json": {"gs://x/a.json.gz": "b1fbc23"}})

    def test_unknown_cloud_version_keeps_the_downloads_and_writes_no_record(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, local, _ = self._built_parquet_without_downloads(d, cloud_version=(None, None))
            self.assertTrue(os.path.exists(local))
            self.assertFalse(os.path.exists(dataset._sources_record_path(out_path)))

    def test_reused_while_cloud_versions_match(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            with mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)), \
                 mock.patch.object(dataset, "_bw2_head_sha", return_value="b1fbc23"):
                self.assertTrue(dataset._parquet_reusable(out_path, sources, force=False))

    def test_rebuilt_when_the_recorded_eh_build_is_no_longer_current(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            with mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)), \
                 mock.patch.object(dataset, "_bw2_head_sha", return_value="c0ffee1"), \
                 mock.patch.object(dataset, "_eh_build_is_current", return_value=False):
                self.assertFalse(dataset._parquet_reusable(out_path, sources, force=False))

    def test_rebuilt_from_a_record_in_the_older_format(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            with open(dataset._sources_record_path(out_path), "w") as f:
                json.dump({"gs://x/a.json.gz": ["md5", 1.0]}, f)
            with mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)):
                self.assertFalse(dataset._parquet_reusable(out_path, sources, force=False))

    def test_rebuilt_when_cloud_version_changed_or_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            for changed in (("other", 1.0), ("md5", 2.0), (None, None)):
                with mock.patch.object(dataset, "_gcs_stat", return_value=changed):
                    self.assertFalse(dataset._parquet_reusable(out_path, sources, force=False))

    def test_rebuilt_without_record(self):
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            os.remove(dataset._sources_record_path(out_path))
            with mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)):
                self.assertFalse(dataset._parquet_reusable(out_path, sources, force=False))

    def test_rebuilt_when_it_records_another_extraction_version_or_none(self):
        # Its columns are the current ones, so only the recorded version tells its rows apart from the ones extracted
        # now (e.g. two no-call rows at a hemizygous locus).
        with tempfile.TemporaryDirectory() as d:
            out_path, _, sources = self._built_parquet_without_downloads(d)
            df = pd.read_parquet(out_path)
            for attrs in ({}, {dataset.EXTRACTION_VERSION_ATTR: dataset.EXTRACTION_VERSION + 1}):
                df.attrs = attrs
                df.to_parquet(out_path, index=False)
                self.assertIn("extraction version", dataset.parquet_contract_complaint(out_path))
                with mock.patch.object(dataset, "_gcs_stat", return_value=("md5", 1.0)), \
                     mock.patch.object(dataset, "_bw2_head_sha", return_value="b1fbc23"), \
                     mock.patch("builtins.print"):
                    self.assertFalse(dataset._parquet_reusable(out_path, sources, force=False), attrs)


class AssembleBranchTest(unittest.TestCase):
    def test_filters_branch_and_writes_labeled_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            src_dir = os.path.join(d, "src")
            os.makedirs(src_dir)
            # Every feature column must be present -- assemble_branch refuses parts that predate
            # the current contract (they would concat to all-NaN for the missing feature).
            base = {c: 1.0 for c in features.raw_columns_needed(features.FULL_FEATURES)}
            base["has_own_quality_metrics"] = True  # part of the contract, though not a feature
            base[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN] = False  # checked against short reads
            with_extraction_version(pd.DataFrame([
                dict(base, **{"locus_id": "1-1-2-A", "eh": 10.0,
                              "true": 10.0, "motif_size": 3, "genotyping_branch": "quick",
                              "spanning_at_called": 5}),
                dict(base, **{"locus_id": "1-3-4-A", "eh": np.nan,
                              "true": 10.0, "motif_size": 3, "genotyping_branch": "quick",
                              "spanning_at_called": 5}),
                dict(base, **{"locus_id": "2-1-2-A", "eh": 14.0,
                              "true": 10.0, "motif_size": 3, "genotyping_branch": "full",
                              "spanning_at_called": 0}),
            ])).to_parquet(os.path.join(src_dir, "combo1.parquet"))

            dataset.assemble_branch(d, "quick", "src")
            quick = pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))
            self.assertEqual(len(quick), 1)  # the NaN-eh row is dropped, the full row excluded
            self.assertEqual(quick.attrs[dataset.EXTRACTION_VERSION_ATTR], dataset.EXTRACTION_VERSION)
            self.assertIsNone(dataset.parquet_contract_complaint(os.path.join(d, "parquet", "quick.parquet")))

            dataset.assemble_branch(d, "full", "src")
            full = pd.read_parquet(os.path.join(d, "parquet", "full.parquet"))
            self.assertEqual(len(full), 1)
            self.assertEqual(full.iloc[0]["genotyping_regime"], "full_nonspanning")

    def test_each_source_keeps_at_most_the_cap_of_representative_rows_per_genotyping_regime(self):
        with tempfile.TemporaryDirectory() as d:
            src_dir = os.path.join(d, "src")
            os.makedirs(src_dir)
            base = {c: 1.0 for c in features.raw_columns_needed(features.FULL_FEATURES)}
            base.update({"has_own_quality_metrics": True, "true": 10.0,
                         "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5,
                         dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN: False})
            for name in ("a", "b"):
                with_extraction_version(pd.DataFrame([dict(base, locus_id="1-%d-%d-A" % (i, i + 1), eh=10.0 + i)
                                                      for i in range(5)])
                                        ).to_parquet(os.path.join(src_dir, "%s.parquet" % name))
            with mock.patch.object(dataset, "MAX_ALLELES_PER_SOURCE_PER_GENOTYPING_REGIME", 3):
                dataset.assemble_branch(d, "quick", "src")
                first = pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))
                dataset.assemble_branch(d, "quick", "src")
                second = pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))
            # The cap bounds each source's REPRESENTATIVE rows; the training-only quota top-up comes on
            # top and is tested in QuotaSampleTest.
            self.assertEqual(first[first["representative"]].groupby("individual").size().to_dict(),
                             {"a": 3, "b": 3})
            self.assertTrue(first["individual"].isin(["a", "b"]).all())
            pd.testing.assert_frame_equal(first, second)  # the subsample is deterministic

    def test_no_parquets_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            dataset.assemble_branch(d, "quick", "src")  # must not raise
            self.assertFalse(os.path.exists(os.path.join(d, "parquet", "quick.parquet")))

    @staticmethod
    def _all_loci_part(path, hom_ref_loci_sampling=dataset.HOM_REF_LOCI_SAMPLING):
        """An all-loci source: 2 representative hom-ref loci, 1 pool-only hom-ref locus, 1 variant locus in the
        pool and 1 variant locus outside it, sampled by the hash ``hom_ref_loci_sampling``."""
        base = {c: 1.0 for c in features.raw_columns_needed(features.FULL_FEATURES)}
        base.update({"has_own_quality_metrics": True, "true": 10.0, "eh": 10.0,
                     "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5,
                     "all_loci_keep_probability": 0.5, dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN: False})
        rows = [dict(base, locus_id="1-1-2-A", variant_locus=False, in_all_loci_pool=True, all_loci_representative=True),
                dict(base, locus_id="1-3-4-A", variant_locus=False, in_all_loci_pool=True, all_loci_representative=True),
                dict(base, locus_id="1-5-6-A", variant_locus=False, in_all_loci_pool=True, all_loci_representative=False),
                dict(base, locus_id="1-7-8-A", variant_locus=True, in_all_loci_pool=True, all_loci_representative=False,
                     true=12.0),
                dict(base, locus_id="1-9-10-A", variant_locus=True, in_all_loci_pool=False,
                     all_loci_representative=False, true=12.0)]
        df = with_extraction_version(pd.DataFrame(rows))
        df.attrs[dataset.HOM_REF_LOCI_SAMPLING_ATTR] = hom_ref_loci_sampling
        df.to_parquet(path)

    def test_all_loci_population_uses_the_representative_rows_and_the_pool(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            self._all_loci_part(os.path.join(d, "src", "a.parquet"))
            dataset.assemble_branch(d, "quick", "src", training_population="all_loci")
            out = pd.read_parquet(os.path.join(d, "parquet_all_loci", "quick.parquet"))
            # Within the cap the whole pool is kept: 2 representative rows plus the 2 other pool rows; the
            # variant locus outside the pool is left out.
            self.assertEqual(len(out), 4)
            self.assertEqual(int(out["representative"].sum()), 2)
            self.assertTrue(out.loc[out["representative"], "all_loci_representative"].all())
            self.assertTrue(out["in_all_loci_pool"].all())
            # The variant-only recipe on the same part keeps the 2 variant-locus rows and writes data/parquet/.
            dataset.assemble_branch(d, "quick", "src")
            self.assertEqual(len(pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))), 2)

    def test_the_all_loci_population_records_the_hom_ref_sampling_hash_of_its_parts(self):
        # pandas keeps attrs through a concat only when every part has the same ones, so parts with other records
        # in their attrs would lose it.
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            for name in ("a", "b"):
                self._all_loci_part(os.path.join(d, "src", "%s.parquet" % name))
            part = pd.read_parquet(os.path.join(d, "src", "b.parquet"))
            part.attrs["another_record"] = "x"
            part.to_parquet(os.path.join(d, "src", "b.parquet"))
            dataset.assemble_branch(d, "quick", "src", training_population="all_loci")
            self.assertEqual(pd.read_parquet(os.path.join(d, "parquet_all_loci", "quick.parquet")).attrs.get(
                dataset.HOM_REF_LOCI_SAMPLING_ATTR), dataset.HOM_REF_LOCI_SAMPLING)

    def test_all_loci_cap_bounds_the_representative_rows_and_tops_up_only_from_the_pool(self):
        df = pd.DataFrame({"genotyping_regime": ["quick"] * 6, "motif_size": [3.0] * 6,
                           "eh": [10.0, 10.0, 10.0, 10.0, 40.0, 40.0],
                           "in_all_loci_pool": [True, True, True, True, True, False],
                           "all_loci_representative": [True, True, True, False, False, False]})
        out = dataset._cap_all_loci_rows_per_genotyping_regime(df, cap=2, seed=1)
        self.assertEqual(int(out["representative"].sum()), 2)            # 3 representative rows, capped to 2
        self.assertTrue(out["in_all_loci_pool"].all())                   # never the row outside the pool
        self.assertIn(40.0, list(out.loc[~out["representative"], "eh"]))  # the rare 120 bp cell is topped up

    def test_all_loci_population_refuses_variant_only_parts(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            write_contract_parquet(os.path.join(d, "src", "old.parquet"))
            with self.assertRaisesRegex(RuntimeError, "without hom-ref loci"):
                dataset.assemble_branch(d, "quick", "src", training_population="all_loci",
                                        drop_truth_contradicted_by_short_reads=False)

    def test_all_loci_population_refuses_parts_sampled_by_another_hash(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            self._all_loci_part(os.path.join(d, "src", "a.parquet"), hom_ref_loci_sampling="crc32")
            with self.assertRaisesRegex(RuntimeError, "sampled by another hash than %s" % dataset.HOM_REF_LOCI_SAMPLING):
                dataset.assemble_branch(d, "quick", "src", training_population="all_loci")
            dataset.assemble_branch(d, "quick", "src")  # the variant-only recipe does not depend on the hash

    def test_all_loci_refusal_names_the_builder_of_each_part(self):
        # A spiked training folder links a base folder's per-source parquets and the spike step's tables.
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            base_dir, spiked_dir = os.path.join(d, "base"), os.path.join(d, "spiked")
            base_part = os.path.join(base_dir, dataset.SOURCE_SUBDIR, "HG002_31x.parquet")
            # Two parts from one spike work folder and one from a second, as train_model.sh's SPIKED_TABLES_DIRS.
            spiked_parts = [os.path.join(d, work, "tables", "HG01106_spiked_%d.parquet" % i)
                            for i, work in enumerate(("work", "work", "work_lower_coverage"))]
            for path in [base_part] + spiked_parts:
                os.makedirs(os.path.dirname(path), exist_ok=True)
            os.makedirs(os.path.join(spiked_dir, dataset.SOURCE_SUBDIR))
            write_contract_parquet(base_part)
            for path in spiked_parts:
                self._all_loci_part(path, hom_ref_loci_sampling="crc32")
            links = [os.path.join(spiked_dir, dataset.SOURCE_SUBDIR, os.path.basename(p))
                     for p in [base_part] + spiked_parts]
            for path, link in zip([base_part] + spiked_parts, links):
                os.symlink(path, link)
            with self.assertRaises(RuntimeError) as raised:
                dataset.assemble_branch(spiked_dir, "quick", dataset.SOURCE_SUBDIR, training_population="all_loci",
                                        drop_truth_contradicted_by_short_reads=False)
            message = str(raised.exception)
            # The variant-only part is rebuilt in its own folder, with the hom-ref loci the all-loci population needs.
            self.assertIn("1 parquet(s) (e.g. %s) -- rebuild with: `python3 dataset.py --build-only --data-dir %s "
                          "--keep-hom-ref-loci`" % (links[0], base_dir), message)
            # The spiked parts are rebuilt by the spike step's tables command, named once per work folder.
            self.assertIn("2 parquet(s) (e.g. %s, %s) -- rebuild with: python3 "
                          "simulated_expansions/spike_in_expansions.py tables --work-dir %s,"
                          % (links[1], links[2], os.path.join(d, "work")), message)
            self.assertIn("1 parquet(s) (e.g. %s) -- rebuild with: python3 "
                          "simulated_expansions/spike_in_expansions.py tables --work-dir %s,"
                          % (links[3], os.path.join(d, "work_lower_coverage")), message)
            self.assertEqual(message.count("spike_in_expansions.py"), 2)

    def _part_with_one_contradicted_locus(self, path, with_the_column=True):
        base = {c: 1.0 for c in features.raw_columns_needed(features.FULL_FEATURES)}
        base.update({"has_own_quality_metrics": True, "true": 10.0, "eh": 12.0,
                     "motif_size": 3, "genotyping_branch": "quick", "spanning_at_called": 5})
        df = with_extraction_version(pd.DataFrame([dict(base, locus_id="1-1-2-A"), dict(base, locus_id="1-3-4-A")]))
        if with_the_column:
            df[dataset.TRUTH_CONTRADICTED_BY_SHORT_READS_COLUMN] = [True, False]
        df.to_parquet(path)

    def test_leaves_out_rows_whose_truth_the_short_reads_contradict(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            self._part_with_one_contradicted_locus(os.path.join(d, "src", "a.parquet"))
            dataset.assemble_branch(d, "quick", "src")
            self.assertEqual(list(pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))["locus_id"]),
                             ["1-3-4-A"])
            dataset.assemble_branch(d, "quick", "src", drop_truth_contradicted_by_short_reads=False)
            self.assertEqual(len(pd.read_parquet(os.path.join(d, "parquet", "quick.parquet"))), 2)

    def test_refuses_parts_never_checked_against_short_reads(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            self._part_with_one_contradicted_locus(os.path.join(d, "src", "a.parquet"), with_the_column=False)
            # The marking command names the data folder (and its held-out folder), not the default ones.
            with self.assertRaisesRegex(RuntimeError, re.escape(
                    "check_truth_genotypes_against_short_reads.py --mark --data-dir %s --heldout-data-dir %s`"
                    % (d, os.path.join(dataset.HERE, "data_eval_43")))):
                dataset.assemble_branch(d, "quick", "src")
            dataset.assemble_branch(d, "quick", "src", drop_truth_contradicted_by_short_reads=False)  # must not raise

    def test_refuses_parts_marked_with_an_earlier_judging_rule(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src"))
            path = os.path.join(d, "src", "a.parquet")
            self._part_with_one_contradicted_locus(path)
            check_truth_genotypes_against_short_reads.write_truth_contradicted_column(
                path, {"1-1-2-A"}, {"measurements": "a.tsv.gz", "judging_rule": "an-earlier-rule"})
            with self.assertRaisesRegex(RuntimeError, "marked with a judging rule other than the current one(.|\\n)*"
                                        "check_truth_genotypes_against_short_reads.py --mark --data-dir %s " % d):
                dataset.assemble_branch(d, "quick", "src")
            check_truth_genotypes_against_short_reads.write_truth_contradicted_column(
                path, {"1-1-2-A"}, {"measurements": "a.tsv.gz",
                                    "judging_rule": check_truth_genotypes_against_short_reads.judging_rule_fingerprint()})
            dataset.assemble_branch(d, "quick", "src")  # must not raise

    def test_a_folder_with_spiked_samples_is_offered_only_what_add_to_training_tables_supports(self):
        # dataset.py refuses such a folder, so its --keep-truth-labels-contradicted-by-short-reads is no way out.
        with tempfile.TemporaryDirectory() as d:
            subdir = os.path.join(d, dataset.SOURCE_SUBDIR)
            os.makedirs(subdir)
            base, spiked = os.path.join(subdir, "HG002_10x.parquet"), os.path.join(subdir, "HG002_spiked_0.parquet")
            self._part_with_one_contradicted_locus(base, with_the_column=False)
            self._part_with_one_contradicted_locus(spiked)
            with self.assertRaises(RuntimeError) as raised:
                dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR)
            self.assertIn("check_truth_genotypes_against_short_reads.py --mark --data-dir %s " % d, str(raised.exception))
            self.assertNotIn("keep-truth-labels-contradicted-by-short-reads", str(raised.exception))
            check_truth_genotypes_against_short_reads.write_truth_contradicted_column(
                base, {"1-1-2-A"}, {"measurements": "a.tsv.gz", "judging_rule": "an-earlier-rule"})
            with self.assertRaises(RuntimeError) as raised:
                dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR)
            self.assertIn("simulated_expansions/add_to_training_tables.py --accept-judging-rule an-earlier-rule",
                          str(raised.exception))
            self.assertNotIn("keep-truth-labels-contradicted-by-short-reads", str(raised.exception))
            dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR, accepted_judging_rules=("an-earlier-rule",))
            # Without the spiked samples, dataset.py assembles the folder and its option to keep every label is offered.
            os.remove(spiked)
            with self.assertRaisesRegex(RuntimeError, "dataset.py --keep-truth-labels-contradicted-by-short-reads"):
                dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR)

    def test_a_handoff_fixed_folder_is_offered_its_builders_option_to_keep_every_label(self):
        # A dataset.py run would replace the folder's parquets with plain e90307c tables.
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_10x.parquet")
            os.makedirs(os.path.dirname(part))
            self._part_with_one_contradicted_locus(part, with_the_column=False)
            open(part + dataset.HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX, "w").close()
            option = ("build_per_source_parquets_with_homopolymer_handoff_fix.py "
                      "--keep-truth-labels-contradicted-by-short-reads")
            for marking_rule in (None, "an-earlier-rule"):
                if marking_rule:
                    check_truth_genotypes_against_short_reads.write_truth_contradicted_column(
                        part, {"1-1-2-A"}, {"measurements": "a.tsv.gz", "judging_rule": marking_rule})
                with self.assertRaises(RuntimeError, msg=marking_rule) as raised:
                    dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR)
                self.assertIn(option, str(raised.exception))
                self.assertNotIn("dataset.py --keep-truth-labels", str(raised.exception))


class RebuildCommandForTest(unittest.TestCase):
    def test_names_the_data_folder_that_owns_the_parquet(self):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            train_dir, heldout_dir = os.path.join(d, "train"), os.path.join(d, "eval")
            os.makedirs(os.path.join(train_dir, dataset.SOURCE_SUBDIR))
            os.makedirs(os.path.join(heldout_dir, "real_43"))
            combo = os.path.join(train_dir, dataset.SOURCE_SUBDIR, "HG002_31x.parquet")
            sample = os.path.join(heldout_dir, "real_43", "HG00438.parquet")
            link = os.path.join(train_dir, dataset.SOURCE_SUBDIR, "HG00438.parquet")
            write_contract_parquet(combo)
            write_contract_parquet(sample)
            os.symlink(sample, link)
            # The rebuild loses the truth marks, so it is followed by the marking (of the held-out folder the training
            # folder's promoted-sample links point into) and the assembly.
            promoted = os.path.join(heldout_dir, "real_43", dataset.PROMOTED_HELDOUT_SAMPLES[0] + ".parquet")
            write_contract_parquet(promoted)
            os.symlink(promoted, os.path.join(train_dir, dataset.SOURCE_SUBDIR, os.path.basename(promoted)))
            self.assertEqual(dataset.rebuild_command_for(combo),
                             "`python3 dataset.py --build-only --data-dir {t}`, then "
                             "`python3 check_truth_genotypes_against_short_reads.py --mark --data-dir {t} "
                             "--heldout-data-dir {h}` (after its measuring jobs: the same without --mark), then "
                             "`python3 dataset.py --data-dir {t}`".format(t=train_dir, h=heldout_dir))
            # The assembly keeps the training populations the folder has.
            os.makedirs(os.path.join(train_dir, "parquet_all_loci"))
            self.assertTrue(dataset.rebuild_command_for(combo).endswith(
                "`python3 dataset.py --data-dir %s --keep-hom-ref-loci --training-population all_loci`" % train_dir))
            # A promoted sample's link in the training tree is rebuilt where its target lives.
            for path in (sample, link):
                self.assertEqual(dataset.rebuild_command_for(path),
                                 "python3 heldout.py --build-only --force --data-dir %s --samples HG00438" % heldout_dir)
            # Asked for the hom-ref loci, the rebuild of a variant-only parquet keeps them.
            self.assertEqual(dataset.rebuild_command_for(sample, keep_hom_ref_loci=True),
                             "python3 heldout.py --build-only --force --data-dir %s --keep-hom-ref-loci "
                             "--samples HG00438" % heldout_dir)

    def test_a_seeking_mode_spiked_table_is_rebuilt_in_that_mode(self):
        # spike_in_expansions.py writes each mode's tables, under that mode's names, to its own folder of the work
        # folder; the training dir links to them.
        with tempfile.TemporaryDirectory() as d:
            work, train_dir = os.path.join(d, "work"), os.path.join(d, "train")
            seeking = os.path.join(work, "tables_seeking", "HG02129_spiked_1400013.parquet")
            training_mode = os.path.join(work, "tables", "HG02129_spiked_400013.parquet")
            for path in (seeking, training_mode):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                write_contract_parquet(path)
                os.makedirs(os.path.join(train_dir, dataset.SOURCE_SUBDIR), exist_ok=True)
                os.symlink(path, os.path.join(train_dir, dataset.SOURCE_SUBDIR, os.path.basename(path)))
            for path in (seeking, os.path.join(train_dir, dataset.SOURCE_SUBDIR, os.path.basename(seeking))):
                self.assertIn("spike_in_expansions.py tables --work-dir %s --analysis-mode seeking,"
                              % os.path.realpath(work), dataset.rebuild_command_for(path))
            for path in (training_mode, os.path.join(train_dir, dataset.SOURCE_SUBDIR, os.path.basename(training_mode))):
                self.assertNotIn("--analysis-mode", dataset.rebuild_command_for(path))

    def test_names_the_handoff_builder_for_its_parquets(self):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            os.makedirs(os.path.join(d, "real_43"))
            sample = os.path.join(d, "real_43", "HG00438.parquet")
            write_contract_parquet(sample)
            open(sample + dataset.HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX, "w").close()
            self.assertIn("build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly "
                          "--out-heldout-data-dir %s " % d, dataset.rebuild_command_for(sample))

    def test_names_the_handoff_builder_for_a_parquet_whose_record_alone_names_the_fix(self):
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            os.makedirs(os.path.join(d, "real_43"))
            sample = os.path.join(d, "real_43", "HG00438.parquet")
            write_contract_parquet(sample)
            with open(dataset._sources_record_path(sample), "w") as f:
                json.dump({"cloud_versions": {}}, f)
            self.assertIn("heldout.py --build-only", dataset.rebuild_command_for(sample))
            with open(dataset._sources_record_path(sample), "w") as f:
                json.dump({"cloud_versions": {}, "homopolymer_handoff_fix": {}}, f)
            self.assertIn("build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly "
                          "--out-heldout-data-dir %s " % d, dataset.rebuild_command_for(sample))

    def test_another_eh_runs_parquet_or_a_refused_eh_build_is_rebuilt_on_hail_batch(self):
        # The local builders read only EH_RESULTS_ROOT's JSONs and refuse an EH build that no longer counts as current.
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)
            os.makedirs(os.path.join(d, dataset.SOURCE_SUBDIR))
            os.makedirs(os.path.join(d, "real_43"))
            combo = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_31x.parquet")
            sample = os.path.join(d, "real_43", "HG00438.parquet")
            other_run = "gs://bucket/expansion_hunter_v2.1"
            for path, root, sample_label in ((combo, other_run, "HG002"), (sample, dataset.EH_RESULTS_ROOT, "HG00438")):
                write_contract_parquet(path)
                with open(dataset._sources_record_path(path), "w") as f:
                    json.dump({"cloud_versions": {},
                               "eh_build_by_json": {"%s/%s/json/a.json.gz" % (root, sample_label): "b1fbc23"}}, f)
            then = ", then the homopolymer hand-off steps of README.md's Building the training tables"
            with mock.patch.object(dataset, "_bw2_head_sha", return_value="b1fbc23"):
                self.assertEqual(dataset.rebuild_command_for(combo),
                                 "`python3 build_per_source_parquets_on_hail_batch.py --no-wait --force-build-step "
                                 "--eh-results-root {r}`, then (after its jobs) `python3 "
                                 "build_per_source_parquets_on_hail_batch.py --download --eh-results-root {r} "
                                 "--data-dir {d} --heldout-data-dir <its held-out data folder>`{then}"
                                 .format(r=other_run, d=d, then=then))
                self.assertIn("heldout.py --build-only", dataset.rebuild_command_for(sample))
            with mock.patch.object(dataset, "_bw2_head_sha", return_value="c0ffee1"), \
                 mock.patch.object(dataset, "_eh_build_is_current", return_value=False):
                self.assertEqual(dataset.rebuild_command_for(sample),
                                 "`python3 build_per_source_parquets_on_hail_batch.py --no-wait --force-build-step`, "
                                 "then (after its jobs) `python3 build_per_source_parquets_on_hail_batch.py --download "
                                 "--data-dir <its training data folder> --heldout-data-dir %s`%s" % (d, then))
            # Without the ExpansionHunter-bw2 checkout the local builders judge no EH build, so neither is it here.
            with mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
                self.assertIn("heldout.py --build-only", dataset.rebuild_command_for(sample))


class LinkPromotedHeldoutSamplesTest(unittest.TestCase):
    def test_symlinks_each_promoted_sample_once(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.parquet")
            pd.DataFrame({"eh": [1.0]}).to_parquet(src)
            with mock.patch.object(heldout, "build_sample", return_value=src) as m:
                dataset._link_promoted_heldout_samples(d, os.path.join(d, "eval"), force=False)
                self.assertEqual(m.call_count, len(dataset.PROMOTED_HELDOUT_SAMPLES))
                self.assertEqual(m.call_args.args[1], os.path.join(d, "eval"))
                for sample in dataset.PROMOTED_HELDOUT_SAMPLES:
                    dst = os.path.join(d, dataset.SOURCE_SUBDIR, "%s.parquet" % sample)
                    self.assertTrue(os.path.islink(dst))
                # a second pass must not re-symlink or crash on an already-existing dst
                dataset._link_promoted_heldout_samples(d, os.path.join(d, "eval"), force=False)

    def test_keep_hom_ref_loci_reaches_every_promoted_sample(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.parquet")
            pd.DataFrame({"eh": [1.0]}).to_parquet(src)
            with mock.patch.object(heldout, "build_sample", return_value=src) as m:
                dataset._link_promoted_heldout_samples(d, os.path.join(d, "eval"), force=False, keep_hom_ref_loci=True)
            self.assertEqual(len(m.call_args_list), len(dataset.PROMOTED_HELDOUT_SAMPLES))
            self.assertTrue(all(c.kwargs["keep_hom_ref_loci"] for c in m.call_args_list))

    def test_sync_replaces_stale_links_and_keeps_combo_files(self):
        # The handoff builder links its own parquets with this, so a link into a previous held-out folder is replaced.
        with tempfile.TemporaryDirectory() as d, mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ("P",)):
            subdir = os.path.join(d, "data", dataset.SOURCE_SUBDIR)
            os.makedirs(subdir)
            old, new = os.path.join(d, "old.parquet"), os.path.join(d, "new.parquet")
            for path in (old, new, os.path.join(subdir, "HG002_31x.parquet")):
                open(path, "w").close()
            os.symlink(old, os.path.join(subdir, "P.parquet"))
            os.symlink(old, os.path.join(subdir, "Q.parquet"))
            dataset.sync_promoted_sample_links(os.path.join(d, "data"), {"P": new})
            self.assertEqual(os.path.realpath(os.path.join(subdir, "P.parquet")), os.path.realpath(new))
            self.assertEqual(sorted(os.listdir(subdir)), ["HG002_31x.parquet", "P.parquet"])

    def test_promoted_samples_come_from_the_held_out_folder_the_data_folder_links_into(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ("P",)):
            data_dir = os.path.join(d, "data.x")
            self.assertEqual(dataset.heldout_data_dir_of(data_dir), os.path.join(dataset.HERE, "data_eval_43"))
            parquets = {}
            for heldout_dir in ("eval.default", "eval.x"):
                parquets[heldout_dir] = os.path.join(d, heldout_dir, "real_43", "P.parquet")
                os.makedirs(os.path.dirname(parquets[heldout_dir]))
                open(parquets[heldout_dir], "w").close()
            link = os.path.join(data_dir, dataset.SOURCE_SUBDIR, "P.parquet")
            os.makedirs(os.path.dirname(link))
            os.symlink(parquets["eval.default"], link)
            # A link into another held-out folder is replaced by one to the parquet built in the given folder.
            with mock.patch.object(heldout, "build_sample", return_value=parquets["eval.x"]) as build_sample, \
                    mock.patch.object(dataset, "build_combo"), mock.patch.object(dataset, "assemble_branch"), \
                    mock.patch("sys.argv", ["dataset.py", "--data-dir", data_dir,
                                            "--heldout-data-dir", os.path.join(d, "eval.x")]):
                dataset.main()
            self.assertEqual(build_sample.call_args.args[1], os.path.join(d, "eval.x"))
            self.assertEqual(os.path.realpath(link), os.path.realpath(parquets["eval.x"]))
            # Without --heldout-data-dir, the folder the links point into is used.
            self.assertEqual(os.path.realpath(dataset.heldout_data_dir_of(data_dir)),
                             os.path.realpath(os.path.join(d, "eval.x")))
            with mock.patch.object(heldout, "build_sample", return_value=parquets["eval.x"]) as build_sample, \
                    mock.patch.object(dataset, "build_combo"), mock.patch.object(dataset, "assemble_branch"), \
                    mock.patch("sys.argv", ["dataset.py", "--data-dir", data_dir]):
                dataset.main()
            self.assertEqual(os.path.realpath(build_sample.call_args.args[1]), os.path.realpath(os.path.join(d, "eval.x")))

    def test_main_passes_keep_hom_ref_loci_to_combos_and_promoted_samples(self):
        with mock.patch.object(dataset, "build_combo") as build_combo, \
             mock.patch.object(dataset, "_link_promoted_heldout_samples") as link, \
             mock.patch.object(dataset, "assemble_branch"), \
             mock.patch("sys.argv", ["dataset.py", "--keep-hom-ref-loci"]):
            dataset.main()
        self.assertEqual(len(build_combo.call_args_list), len(dataset.COMBOS))
        self.assertTrue(all(c.kwargs["keep_hom_ref_loci"] for c in build_combo.call_args_list))
        self.assertTrue(link.call_args.kwargs["keep_hom_ref_loci"])


class PromotedHeldoutSamplesTest(unittest.TestCase):
    def test_disjoint_from_remaining_heldout_samples(self):
        self.assertEqual(set(dataset.PROMOTED_HELDOUT_SAMPLES) & set(heldout.SAMPLES), set())


class AssertParquetsUpToDateTest(unittest.TestCase):
    def _setup(self, d):
        """Builds a minimal data_dir with one combo's JSON + truth TSV under _downloads; returns them."""
        os.makedirs(os.path.join(d, "parquet"))
        combo_dl = os.path.join(d, dataset.SOURCE_SUBDIR, "_downloads", "HG002_31x")
        os.makedirs(combo_dl)
        json_p = os.path.join(combo_dl, "HG002.EHv5.shard000.json.gz")
        open(json_p, "w").close()
        tsv_p = os.path.join(d, dataset.SOURCE_SUBDIR, "_downloads", "HG002",
                             "HG002.tandem_repeat_genotypes.tsv.gz")
        os.makedirs(os.path.dirname(tsv_p))
        open(tsv_p, "w").close()
        return json_p, tsv_p

    def _write_parquets(self, d):
        for b in ("quick", "full"):
            path = os.path.join(d, "parquet", "%s.parquet" % b)
            record_source_parquets(d, write_contract_parquet(path)).to_parquet(path, index=False)

    def test_missing_parquet_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            self._setup(d)  # upstream present, but no parquet written
            with self.assertRaises(SystemExit):
                dataset.assert_parquets_up_to_date(d)

    def test_the_suggested_command_rebuilds_the_checked_population_and_keeps_the_hom_ref_loci(self):
        # No --force (it would rebuild every per-source parquet), and --keep-hom-ref-loci wherever a rebuild
        # without it would replace per-source parquets that keep the hom-ref loci with variant-only ones.
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            self._setup(d)
            # A rebuilt per-source parquet loses its truth marks, so the build, marking and assembly are separate.
            self.assertEqual(dataset.command_that_builds_branch_parquets(d, "parquet"),
                             "`python3 dataset.py --build-only --data-dir {d}`, then "
                             "`python3 check_truth_genotypes_against_short_reads.py --mark --data-dir {d} "
                             "--heldout-data-dir {h}` (after its measuring jobs: the same without --mark), then "
                             "`python3 dataset.py --data-dir {d}`".format(d=d, h=os.path.join(dataset.HERE, "data_eval_43")))
            with self.assertRaises(SystemExit) as raised:
                dataset.assert_parquets_up_to_date(d, parquet_subdir="parquet_all_loci")
            self.assertIn("`python3 dataset.py --build-only --data-dir %s --keep-hom-ref-loci`" % d, str(raised.exception))
            self.assertIn("`python3 dataset.py --data-dir %s --keep-hom-ref-loci --training-population all_loci`" % d,
                          str(raised.exception))
            part = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_31x.parquet")
            write_contract_parquet(part).assign(variant_locus=True).to_parquet(part, index=False)
            self.assertTrue(dataset.command_that_builds_branch_parquets(d, "parquet").endswith(
                "`python3 dataset.py --data-dir %s --keep-hom-ref-loci`" % d))

    def test_a_handoff_fixed_folder_is_rebuilt_by_the_handoff_builder_not_dataset_py(self):
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_10x.parquet")
            os.makedirs(os.path.dirname(part))
            write_contract_parquet(part)
            open(part + dataset.HOMOPOLYMER_HANDOFF_FIX_SUMMARY_SUFFIX, "w").close()
            command = dataset.command_that_builds_branch_parquets(d, "parquet")
            self.assertIn("build_per_source_parquets_with_homopolymer_handoff_fix.py --skip-assembly --out-data-dir %s"
                          % d, command)
            self.assertNotIn("dataset.py --data-dir", command)

    def test_a_folder_of_another_eh_runs_parquets_is_rebuilt_on_hail_batch_not_dataset_py(self):
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, dataset.SOURCE_SUBDIR, "HG002_10x.parquet")
            os.makedirs(os.path.dirname(part))
            write_contract_parquet(part)
            with open(dataset._sources_record_path(part), "w") as f:
                json.dump({"cloud_versions": {},
                           "eh_build_by_json": {"gs://bucket/other_run/HG002_10x/json/a.json.gz": "b1fbc23"}}, f)
            with mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
                command = dataset.command_that_builds_branch_parquets(d, "parquet")
            self.assertIn("`python3 build_per_source_parquets_on_hail_batch.py --download --eh-results-root "
                          "gs://bucket/other_run --data-dir %s --heldout-data-dir <its held-out data folder>`" % d,
                          command)
            self.assertNotIn("python3 dataset.py", command)
            # The hand-off builder assembles the training tables in its own folder, so the retry has to name it.
            self.assertIn("the same hand-off command without --skip-assembly (which assembles the training tables in "
                          "its --out-data-dir, not in %s, whose per-source parquets dataset.py refuses: pass that "
                          "folder as --data-dir instead)" % d, command)

    def test_a_folder_with_spiked_samples_is_rebuilt_by_add_to_training_tables_not_dataset_py(self):
        # Its per-source parquets are links into another data folder, which a dataset.py rebuild would overwrite.
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, dataset.SOURCE_SUBDIR))
            write_contract_parquet(os.path.join(d, dataset.SOURCE_SUBDIR, "HG01106.parquet"))
            self.assertFalse(dataset.holds_spiked_samples(d))
            write_contract_parquet(os.path.join(d, dataset.SOURCE_SUBDIR, "HG01106_spiked_0.parquet"))
            self.assertTrue(dataset.holds_spiked_samples(d))
            self.assertIn("simulated_expansions/add_to_training_tables.py",
                          dataset.command_that_builds_branch_parquets(d, "parquet"))
            # Every option the command needs is named (add_to_training_tables.py requires --spiked-tables-dir).
            self.assertIn("--spiked-tables-dir", dataset.command_that_builds_branch_parquets(d, "parquet"))
            self.assertNotIn("--training-population", dataset.command_that_builds_branch_parquets(d, "parquet"))
            self.assertIn("--training-population all_loci",
                          dataset.command_that_builds_branch_parquets(d, "parquet_all_loci"))
            # An off-contract spiked part is rebuilt by the spike step's tables command.
            self.assertIn("spike_in_expansions.py tables --work-dir", dataset.rebuild_command_for(
                os.path.join(d, dataset.SOURCE_SUBDIR, "HG01106_spiked_0.parquet")))
            # A link to a spiked parquet that a later run removed makes the tables stale instead of crashing the check.
            os.makedirs(os.path.join(d, "parquet"))
            for branch in ("quick", "full"):
                write_contract_parquet(os.path.join(d, "parquet", "%s.parquet" % branch))
            os.symlink(os.path.join(d, "removed.parquet"), os.path.join(d, dataset.SOURCE_SUBDIR, "P_spiked_1.parquet"))
            with mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()), self.assertRaises(SystemExit) as raised:
                dataset.assert_parquets_up_to_date(d)
            self.assertIn("STALE", str(raised.exception))
            with mock.patch("sys.argv", ["dataset.py", "--data-dir", d]), mock.patch("sys.stderr"), \
                    self.assertRaises(SystemExit), mock.patch.object(dataset, "build_combo") as build_combo:
                dataset.main()
            build_combo.assert_not_called()

    def test_stale_parquet_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            json_p, _ = self._setup(d)
            self._write_parquets(d)
            future = os.path.getmtime(os.path.join(d, "parquet", "quick.parquet")) + 100
            os.utime(json_p, (future, future))  # an upstream JSON now newer than the parquet
            with self.assertRaises(SystemExit):
                dataset.assert_parquets_up_to_date(d)

    def test_fresh_parquet_ok(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            json_p, tsv_p = self._setup(d)
            self._write_parquets(d)
            newer = max(os.path.getmtime(json_p), os.path.getmtime(tsv_p)) + 100
            for b in ("quick", "full"):
                os.utime(os.path.join(d, "parquet", "%s.parquet" % b), (newer, newer))
            dataset.assert_parquets_up_to_date(d)  # must not raise

    def test_a_table_assembled_from_other_per_source_parquets_than_there_now_exits(self):
        # add_to_training_tables.py relinks every per-source parquet but assembles only the populations asked for, so
        # a removed part, or a link to an older file, leaves no file newer than the other population's tables.
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            source_dir = os.path.join(d, dataset.SOURCE_SUBDIR)
            older_b = os.path.join(d, "older", "b.parquet")
            for path in [os.path.join(d, "parts", "%s.parquet" % name) for name in ("a", "b")] + [older_b]:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                AssembleBranchTest._all_loci_part(path)
            os.utime(older_b, (0, 0))
            os.makedirs(source_dir)
            for name in ("a", "b"):
                os.symlink(os.path.join(d, "parts", "%s.parquet" % name), os.path.join(source_dir, "%s.parquet" % name))

            def check():
                dataset.assert_parquets_up_to_date(d, branches=("quick",), parquet_subdir="parquet_all_loci")

            dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR, training_population="all_loci")
            check()  # must not raise
            os.remove(os.path.join(source_dir, "b.parquet"))
            os.symlink(older_b, os.path.join(source_dir, "b.parquet"))
            with self.assertRaisesRegex(SystemExit, "does not record being assembled from the per-source parquets"):
                check()
            os.remove(os.path.join(source_dir, "b.parquet"))
            with self.assertRaisesRegex(SystemExit, "does not record being assembled from the per-source parquets"):
                check()
            dataset.assemble_branch(d, "quick", dataset.SOURCE_SUBDIR, training_population="all_loci")
            check()  # must not raise

    def test_an_all_loci_table_without_the_current_hom_ref_sample_exits_even_when_fresh_and_on_contract(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
            json_p, tsv_p = self._setup(d)
            os.makedirs(os.path.join(d, "parquet_all_loci"))
            newer = max(os.path.getmtime(json_p), os.path.getmtime(tsv_p)) + 100
            for sampling in (None, "crc32", dataset.HOM_REF_LOCI_SAMPLING):
                for b in ("quick", "full"):
                    path = os.path.join(d, "parquet_all_loci", "%s.parquet" % b)
                    df = record_source_parquets(d, write_contract_parquet(path).assign(variant_locus=False))
                    if sampling:
                        df.attrs[dataset.HOM_REF_LOCI_SAMPLING_ATTR] = sampling
                    df.to_parquet(path, index=False)
                    os.utime(path, (newer, newer))
                if sampling == dataset.HOM_REF_LOCI_SAMPLING:
                    dataset.assert_parquets_up_to_date(d, parquet_subdir="parquet_all_loci")  # must not raise
                else:
                    with self.assertRaisesRegex(SystemExit, "sampled by the current hash", msg=sampling):
                        dataset.assert_parquets_up_to_date(d, parquet_subdir="parquet_all_loci")

    def test_off_contract_parquet_exits_even_when_mtimes_are_fine(self):
        # float32 feature columns and a missing feature column both leave every upstream mtime
        # untouched, so only the contract check can catch them.
        for damage in ("float32", "missing_column"):
            with tempfile.TemporaryDirectory() as d, \
                 mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()):
                json_p, tsv_p = self._setup(d)
                for b in ("quick", "full"):
                    path = os.path.join(d, "parquet", "%s.parquet" % b)
                    df = write_contract_parquet(path)
                    if damage == "float32":
                        df["coverage"] = df["coverage"].astype(np.float32)
                    else:
                        df = df.drop(columns=["coverage"])
                    record_source_parquets(d, df).to_parquet(path, index=False)
                newer = max(os.path.getmtime(json_p), os.path.getmtime(tsv_p)) + 100
                for b in ("quick", "full"):
                    os.utime(os.path.join(d, "parquet", "%s.parquet" % b), (newer, newer))
                with self.assertRaises(SystemExit, msg=damage):
                    dataset.assert_parquets_up_to_date(d)


class DePromotedSymlinkCleanupTest(unittest.TestCase):
    """De-promoting a sample must remove its training-pool symlink, or it leaks: assemble_branch
    globs *.parquet for training while the sample is back in heldout.SAMPLES for evaluation.
    """

    def _setup(self, d):
        src_dir = os.path.join(d, "src")
        subdir = os.path.join(d, "data", dataset.SOURCE_SUBDIR)
        os.makedirs(src_dir)
        os.makedirs(subdir)
        for sample in ("KEPT", "DROPPED"):
            src = os.path.join(src_dir, "%s.parquet" % sample)
            open(src, "w").close()
            os.symlink(src, os.path.join(subdir, "%s.parquet" % sample))
        open(os.path.join(subdir, "HG002_31x.parquet"), "w").close()  # a real combo parquet
        return subdir, src_dir

    def test_symlink_for_a_de_promoted_sample_is_removed(self):
        with tempfile.TemporaryDirectory() as d:
            subdir, src_dir = self._setup(d)
            import heldout as heldout_module
            with mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ("KEPT",)), \
                 mock.patch.object(heldout_module, "build_sample",
                                   side_effect=lambda s, dd, force, keep_hom_ref_loci:
                                   os.path.join(src_dir, "%s.parquet" % s)):
                dataset._link_promoted_heldout_samples(os.path.join(d, "data"), src_dir, force=False)
            remaining = sorted(os.path.basename(p) for p in glob.glob(os.path.join(subdir, "*.parquet")))
            self.assertEqual(remaining, ["HG002_31x.parquet", "KEPT.parquet"])

    def test_real_combo_parquets_are_never_removed(self):
        # Only symlinks are pruned -- a real per-combo parquet is expensive to rebuild.
        with tempfile.TemporaryDirectory() as d:
            subdir, src_dir = self._setup(d)
            import heldout as heldout_module
            with mock.patch.object(dataset, "PROMOTED_HELDOUT_SAMPLES", ()), \
                 mock.patch.object(heldout_module, "build_sample",
                                   side_effect=AssertionError("nothing to build")):
                dataset._link_promoted_heldout_samples(os.path.join(d, "data"), src_dir, force=False)
            remaining = sorted(os.path.basename(p) for p in glob.glob(os.path.join(subdir, "*.parquet")))
            self.assertEqual(remaining, ["HG002_31x.parquet"])


class AssertEhBuildMatchesTest(unittest.TestCase):
    def setUp(self):
        # Keep these tests off the local ExpansionHunter-bw2 checkout (PastBuildOnlyCommitsTest covers it).
        patcher = mock.patch.object(dataset, "_past_build_only_commits", side_effect=lambda sha: sha)
        self.past_build_only_commits = patcher.start()
        self.addCleanup(patcher.stop)
        # FileChangedOnlyByCommitsThatChangeNoEhJsonFieldTest covers this one.
        patcher = mock.patch.object(dataset, "_file_changed_only_by_commits_that_change_no_eh_json_field",
                                    return_value=False)
        self.file_changed_only_by_commits_that_change_no_eh_json_field = patcher.start()
        self.addCleanup(patcher.stop)

    def _json(self, path, version):
        with gzip.open(path, "wt") as f:
            json.dump({"RunInfo": {"Version": version}}, f)
        return path

    def test_older_build_with_only_files_outside_the_binary_changed_since_passes(self):
        changed = ["utils/generate_multisample_tsv.py", ".gitignore", "mode_consistency_and_accuracy_tests.py"]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="95979d6"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=changed):
            p = self._json(os.path.join(d, "a.json.gz"), "5656d6a")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_older_build_with_files_changed_only_by_commits_that_change_no_eh_json_field_passes(self):
        self.file_changed_only_by_commits_that_change_no_eh_json_field.side_effect = (
            lambda sha, path: path == "ehunter/io/StreamingOutputMerge.cpp")
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="95979d6"):
            p = self._json(os.path.join(d, "a.json.gz"), "5656d6a")
            with mock.patch.object(dataset, "_bw2_files_changed_since",
                                   return_value=["ehunter/io/StreamingOutputMerge.cpp"]):
                dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise
            with mock.patch.object(dataset, "_bw2_files_changed_since",
                                   return_value=["ehunter/io/StreamingOutputMerge.cpp", "ehunter/app/Main.cpp"]):
                with self.assertRaises(SystemExit):
                    dataset.assert_eh_build_matches("combo", [("json shard 0", p)])

    def test_mismatched_build_sha_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="7ee80de"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=["ehunter/app/Main.cpp"]):
            p = self._json(os.path.join(d, "a.json.gz"), "3789ba4")
            with self.assertRaises(SystemExit):
                dataset.assert_eh_build_matches("combo", [("json shard 0", p)])

    def test_matching_build_sha_passes(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="7ee80de"):
            p = self._json(os.path.join(d, "a.json.gz"), "7ee80de")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_older_build_with_only_doc_and_digest_changes_since_passes(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="7ee80de"), \
             mock.patch.object(dataset, "_bw2_files_changed_since",
                               return_value=["README.md", "docker/sha256.txt", ".github/workflows/docker.yml"]):
            p = self._json(os.path.join(d, "a.json.gz"), "3789ba4")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_older_build_with_only_vcf_writer_changes_since_passes(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="b5ef91d"), \
             mock.patch.object(dataset, "_bw2_files_changed_since",
                               return_value=["ehunter/io/VcfWriter.cpp", "example/output/repeats.vcf"]):
            p = self._json(os.path.join(d, "a.json.gz"), "b1fbc23")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_older_build_with_only_an_embedded_model_swap_since_passes(self):
        changed = ["ehunter/data/genotype_quality_model_from_HG002_and_CHM1_CHM13.20261004.json.gz",
                   "ehunter/data/README.md", "ehunter/CMakeLists.txt"]
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="feed123"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=changed), \
             mock.patch.object(dataset, "_cmake_change_only_swaps_the_embedded_model", return_value=True):
            p = self._json(os.path.join(d, "a.json.gz"), "b1fbc23")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_older_build_with_other_cmake_changes_since_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="feed123"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=["ehunter/CMakeLists.txt"]), \
             mock.patch.object(dataset, "_cmake_change_only_swaps_the_embedded_model", return_value=False):
            p = self._json(os.path.join(d, "a.json.gz"), "b1fbc23")
            with self.assertRaises(SystemExit):
                dataset.assert_eh_build_matches("combo", [("json shard 0", p)])

    def test_cmake_change_is_judged_by_its_changed_lines(self):
        diff = ("--- a/ehunter/CMakeLists.txt\n+++ b/ehunter/CMakeLists.txt\n@@ -74 +74 @@\n"
                "-set(GQ_MODEL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/data/genotype_quality_model_a.json.gz)\n"
                "+set(GQ_MODEL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/data/genotype_quality_model_b.json.gz)\n")
        for extra, expected in (("", True), ("+add_compile_options(-O3)\n", False)):
            result = mock.Mock(returncode=0, stdout=diff + extra)
            with mock.patch.object(dataset.subprocess, "run", return_value=result):
                self.assertEqual(dataset._cmake_change_only_swaps_the_embedded_model("b1fbc23"), expected)

    def test_older_build_with_only_the_inrepeat_feature_wiring_since_passes(self):
        changed = ["ehunter/genotype_quality/GenotypeQualityFeatures.cpp",
                   "ehunter/genotype_quality/GenotypeQualityFeatures.hh", "ehunter/io/JsonWriter.cpp",
                   "ehunter/tests/GenotypeQualityFeaturesTest.cpp"]
        diff = ("--- a/ehunter/io/JsonWriter.cpp\n+++ b/ehunter/io/JsonWriter.cpp\n@@ -324 +324,2 @@\n"
                "-                    .numDistinctAlleles = numDistinctAlleles};\n"
                "+                    .numDistinctAlleles = numDistinctAlleles,\n"
                "+                    .inrepeatReads = &repeatFindings.countsOfInrepeatReads()};\n")
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="feed123"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=changed), \
             mock.patch.object(dataset.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=diff)):
            p = self._json(os.path.join(d, "a.json.gz"), "b1fbc23")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_json_writer_change_beyond_the_model_wiring_counts(self):
        diff = ("--- a/ehunter/io/JsonWriter.cpp\n+++ b/ehunter/io/JsonWriter.cpp\n@@ -224 +224 @@\n"
                '+    record_["NewField"] = 1;\n')
        with mock.patch.object(dataset.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=diff)):
            self.assertFalse(dataset._json_writer_change_leaves_the_eh_json_fields_unchanged(
                "b1fbc23", "ehunter/io/JsonWriter.cpp"))

    def test_older_build_with_only_the_model_annotation_change_since_passes(self):
        # ExpansionHunter-bw2 fd71238: the length correction factor is written as 1 where pOk >= 0.5, plus comments.
        cpp_diff = ("--- a/ehunter/io/JsonWriter.cpp\n+++ b/ehunter/io/JsonWriter.cpp\n@@ -363,2 +363,8 @@\n"
                    '-                alleleRecord["PredictedLengthCorrectionFactor"] = '
                    "round3(pred.lengthCorrectionFactor);\n"
                    '-                alleleRecord["pOk"] = round3(pred.pOk);\n'
                    "+                // The length correction is meant only for calls the model doubts (pOk < 0.5).\n"
                    "+                const double writtenPOk = round3(pred.pOk);\n"
                    '+                alleleRecord["PredictedLengthCorrectionFactor"]\n'
                    "+                    = writtenPOk < 0.5 ? round3(pred.lengthCorrectionFactor) : 1.0;\n"
                    '+                alleleRecord["pOk"] = writtenPOk;\n')
        hh_diff = ("--- a/ehunter/io/JsonWriter.hh\n+++ b/ehunter/io/JsonWriter.hh\n@@ -45,0 +46 @@\n"
                   "+    // PredictedLengthCorrectionFactor is written as 1 where the written pOk is 0.5 or more.\n")

        def git_diff(command, **kwargs):
            return mock.Mock(returncode=0, stdout=cpp_diff if command[-1].endswith(".cpp") else hh_diff)

        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="feed123"), \
             mock.patch.object(dataset, "_bw2_files_changed_since",
                               return_value=["ehunter/io/JsonWriter.cpp", "ehunter/io/JsonWriter.hh"]), \
             mock.patch.object(dataset.subprocess, "run", side_effect=git_diff):
            p = self._json(os.path.join(d, "a.json.gz"), "b1fbc23")
            dataset.assert_eh_build_matches("combo", [("json shard 0", p)])  # must not raise

    def test_json_writer_header_change_beyond_comments_counts(self):
        diff = ("--- a/ehunter/io/JsonWriter.hh\n+++ b/ehunter/io/JsonWriter.hh\n@@ -45,0 +46 @@\n"
                "+    void writeNewField();\n")
        with mock.patch.object(dataset.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=diff)):
            self.assertFalse(dataset._json_writer_change_leaves_the_eh_json_fields_unchanged(
                "b1fbc23", "ehunter/io/JsonWriter.hh"))

    def test_changed_lines_keep_source_lines_that_look_like_file_headers(self):
        stdout = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -3 +3 @@\n---i;\n+++i;\n"
        with mock.patch.object(dataset.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=stdout)):
            self.assertEqual(dataset._changed_lines_since("b1fbc23", "ehunter/io/JsonWriter.cpp"), ["--i;", "++i;"])

    def test_build_is_judged_from_past_the_build_only_commits(self):
        self.past_build_only_commits.side_effect = lambda sha: "ba9ad21" if sha == "b1fbc23" else sha
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="feed123"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=["docker/sha256.txt"]) as changed:
            dataset.assert_eh_build_matches("combo", [("json shard 0", self._json(os.path.join(d, "a.json.gz"),
                                                                                    "b1fbc23"))])  # must not raise
        changed.assert_called_once_with("ba9ad21")

    def test_older_build_with_source_changes_since_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="7ee80de"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=["README.md", "ehunter/app/Main.cpp"]):
            p = self._json(os.path.join(d, "a.json.gz"), "3789ba4")
            with self.assertRaises(SystemExit):
                dataset.assert_eh_build_matches("combo", [("json shard 0", p)])

    def test_build_unknown_to_the_local_checkout_exits(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(dataset, "_bw2_head_sha", return_value="7ee80de"), \
             mock.patch.object(dataset, "_bw2_files_changed_since", return_value=None):
            p = self._json(os.path.join(d, "a.json.gz"), "unknown")
            with self.assertRaises(SystemExit):
                dataset.assert_eh_build_matches("combo", [("json shard 0", p)])

    def test_no_local_checkout_skips_the_check(self):
        # Without the checkout there is no HEAD to compare against, so the JSON is never even opened.
        with mock.patch.object(dataset, "_bw2_head_sha", return_value=None):
            dataset.assert_eh_build_matches("combo", [("json shard 0", "/nonexistent.json.gz")])


class PastBuildOnlyCommitsTest(unittest.TestCase):
    FIRST, SECOND = "45c7c07" + "1" * 33, "ba9ad21" + "2" * 33  # a chain: parent -> FIRST -> SECOND
    PARENT, OTHER = "b1fbc23" + "3" * 33, "c0ffee1" + "4" * 33

    def _past(self, stamped_commit, git_ok=True):
        def run(cmd, **kwargs):
            if "log" in cmd:  # each build-only commit with its parents
                return mock.Mock(returncode=0, stdout="%s %s\n%s %s\n" % (self.FIRST, self.PARENT,
                                                                         self.SECOND, self.FIRST))
            return mock.Mock(returncode=0 if git_ok else 128, stdout=stamped_commit + "\n")  # rev-parse
        with mock.patch.object(dataset.subprocess, "run", side_effect=run):
            return dataset._past_build_only_commits(stamped_commit[:7])

    def test_follows_the_chain_from_its_parent(self):
        self.assertEqual(self._past(self.PARENT), self.SECOND)

    def test_follows_the_rest_of_the_chain_from_inside_it(self):
        self.assertEqual(self._past(self.FIRST), self.SECOND)

    def test_does_not_move_a_commit_the_chain_does_not_start_from(self):
        self.assertEqual(self._past(self.OTHER), self.OTHER)

    def test_unknown_commit_is_returned_unchanged(self):
        self.assertEqual(self._past(self.OTHER, git_ok=False), self.OTHER[:7])


class FileChangedOnlyByCommitsThatChangeNoEhJsonFieldTest(unittest.TestCase):
    def test_only_listed_commits_excuse_a_file(self):
        layout_commit = "9d6ee75d10c07dbce02ba050a651bbb28ddd54ec"
        sample_id_cap_commit = "19ccdeb635feea7e1bb67c1fe4489d3bbf83d8fa"
        other_commit = "5656d6a" + "0" * 33
        cases = [
            (f"{sample_id_cap_commit}\n{layout_commit}\n", 0, True),
            (f"{sample_id_cap_commit}\n{other_commit}\n", 0, False),
            ("", 0, False),
            (f"{layout_commit}\n", 128, False),
        ]
        for stdout, returncode, expected in cases:
            with self.subTest(stdout=stdout, returncode=returncode), \
                 mock.patch.object(dataset.subprocess, "run",
                                   return_value=mock.Mock(returncode=returncode, stdout=stdout)):
                self.assertEqual(dataset._file_changed_only_by_commits_that_change_no_eh_json_field(
                    "5656d6a", "ehunter/io/JsonWriter.cpp"), expected)


class AssertPartsShareFeatureContractTest(unittest.TestCase):
    def _write(self, path, columns):
        df = with_extraction_version(pd.DataFrame({c: np.ones(1, dtype=np.float64) for c in columns}))
        df["has_own_quality_metrics"] = True   # part of the contract, though not a feature
        df.to_parquet(path, index=False)

    def test_accepts_parts_carrying_the_full_contract(self):
        cols = features.raw_columns_needed(features.FULL_FEATURES)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.parquet")
            self._write(p, cols)
            dataset._assert_parts_share_feature_contract([p])  # no raise

    def test_rejects_a_part_missing_a_new_feature_column(self):
        cols = [c for c in features.raw_columns_needed(features.FULL_FEATURES) if c != "coverage"]
        with tempfile.TemporaryDirectory() as d:
            good = os.path.join(d, "new.parquet")
            stale = os.path.join(d, "old.parquet")
            self._write(good, cols + ["coverage"])
            self._write(stale, cols)
            with self.assertRaises(RuntimeError) as ctx:
                dataset._assert_parts_share_feature_contract([good, stale])
            self.assertIn("old.parquet", str(ctx.exception))
            self.assertIn("coverage", str(ctx.exception))
            self.assertNotIn("new.parquet", str(ctx.exception))

    def test_names_each_complaint_and_its_rebuild_command_once(self):
        # Every spiked part of a work folder shares one complaint and one rebuild command.
        cols = [c for c in features.raw_columns_needed(features.FULL_FEATURES) if c != "coverage"]
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "tables"))
            stale = [os.path.join(d, "tables", "HG01106_spiked_%d.parquet" % i) for i in range(5)]
            for path in stale:
                self._write(path, cols)
            with self.assertRaises(RuntimeError) as ctx:
                dataset._assert_parts_share_feature_contract(stale)
            message = str(ctx.exception)
            self.assertIn("5 per-combo parquet(s)", message)
            self.assertEqual(message.count("missing feature column(s)"), 1)
            self.assertEqual(message.count("rebuild with:"), 1)
            self.assertIn("5 parquet(s) (e.g. %s) -- rebuild with: python3 simulated_expansions/spike_in_expansions.py "
                          "tables" % ", ".join(stale[:3]), message)
            self.assertNotIn(stale[3], message)


class AllLociPopulationNeedsHomRefLociTest(unittest.TestCase):
    def test_refused_before_any_per_source_parquet_is_built(self):
        argv = ["dataset.py", "--data-dir", "D", "--training-population", "all_loci"]
        with mock.patch("sys.argv", argv), mock.patch.object(dataset, "build_combo") as build_combo, \
             mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            dataset.main()
        build_combo.assert_not_called()


if __name__ == "__main__":
    unittest.main()
