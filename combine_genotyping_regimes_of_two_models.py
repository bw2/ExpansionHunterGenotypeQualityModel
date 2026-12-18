"""Builds a genotype quality model from some genotyping regimes of one model and the remaining regimes of another.

``train.py`` fits each genotyping regime's heads independently of the other regimes', so a model whose regimes come from
two training runs is as valid as one from a single run. ``train_model.sh`` uses this to give each regime its own
training recipe: quick and full_spanning train with direction heads on the all-loci tables (variant-locus rows plus
500,000 hom-ref-locus rows) and length heads on the variant-locus rows, full_nonspanning on the variant-locus tables
(``--regimes-from-first-model quick full_spanning``). The two models must declare the same feature names and format
version. The output is written the way ``train.py`` writes models (``model.gzipped_json``: gzip with mtime 0 and no
file name), so the same inputs give the same bytes.

Usage:
    python3 combine_genotyping_regimes_of_two_models.py \\
        --first-model FIRST_MODEL.json.gz --second-model SECOND_MODEL.json.gz \\
        --regimes-from-first-model quick full_spanning --out MODEL.json.gz
"""

import argparse

import features
import model as M

MODEL_KEYS = {"format_version", "feature_names", "genotyping_regimes"}
# Optional: what each regime was trained from (train.training_provenance), carried along with its regime
OPTIONAL_MODEL_KEYS = {"training_provenance"}


def combine_genotyping_regimes(first_model, second_model, regimes_from_first_model=("quick",)):
    """Returns a combined model taking ``regimes_from_first_model`` from ``first_model`` and the remaining
    regimes of ``features.GENOTYPING_REGIMES`` from ``second_model``.

    Args:
        first_model: Model dict supplying ``regimes_from_first_model`` (default: ``("quick",)``).
        second_model: Model dict supplying the remaining regimes and top-level metadata.
        regimes_from_first_model: Iterable of regime names to take from ``first_model``.

    Returns:
        The combined model dict, with the keys in ``second_model``'s order and the regimes in quick,
        full_spanning, full_nonspanning order.

    Raises:
        ValueError: if the models differ in ``format_version`` or ``feature_names``, either lacks one of
            ``MODEL_KEYS`` or has keys beyond ``MODEL_KEYS`` and ``OPTIONAL_MODEL_KEYS``, ``regimes_from_first_model`` names an unknown regime, or a source model lacks any regime
            taken from it.
    """
    for model in (first_model, second_model):
        if not MODEL_KEYS <= set(model) <= MODEL_KEYS | OPTIONAL_MODEL_KEYS:
            raise ValueError("unexpected model keys %s (expected %s, optionally with %s)"
                             % (sorted(model), sorted(MODEL_KEYS), sorted(OPTIONAL_MODEL_KEYS)))
    for key in ("format_version", "feature_names"):
        if first_model[key] != second_model[key]:
            raise ValueError("the two models differ in %s" % key)
    first_set = set(regimes_from_first_model)
    unknown = sorted(first_set - set(features.GENOTYPING_REGIMES))
    if unknown:
        raise ValueError("unknown genotyping regimes %s (expected subset of %s)"
                         % (unknown, list(features.GENOTYPING_REGIMES)))
    first_regimes = [r for r in features.GENOTYPING_REGIMES if r in first_set]
    second_regimes = [r for r in features.GENOTYPING_REGIMES if r not in first_set]
    first_model_regimes = first_model["genotyping_regimes"]
    second_model_regimes = second_model["genotyping_regimes"]
    missing_first = [r for r in first_regimes if r not in first_model_regimes]
    if missing_first:
        raise ValueError("first model is missing genotyping_regimes %s" % missing_first)
    missing_second = [r for r in second_regimes if r not in second_model_regimes]
    if missing_second:
        raise ValueError("second model is missing genotyping_regimes %s" % missing_second)
    combined_regimes = {
        r: (first_model_regimes[r] if r in first_set else second_model_regimes[r])
        for r in features.GENOTYPING_REGIMES
    }
    combined = dict(second_model, genotyping_regimes=combined_regimes)
    combined.pop("training_provenance", None)
    provenance = {}
    for r in features.GENOTYPING_REGIMES:
        source = first_model if r in first_set else second_model
        if r in source.get("training_provenance", {}):
            provenance[r] = source["training_provenance"][r]
    if provenance:
        combined["training_provenance"] = provenance
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The second flag name of each model is its earlier name, kept so existing commands still work.
    parser.add_argument("--first-model", "--model-to-take-quick-regime-from", required=True)
    parser.add_argument("--second-model", "--model-to-take-full-genotyper-regimes-from", required=True)
    parser.add_argument("--regimes-from-first-model", nargs="+", choices=features.GENOTYPING_REGIMES,
                        default=["quick"],
                        help="regimes to take from --first-model (default: quick); remaining regimes come from "
                             "--second-model")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.endswith(".gz"):
        parser.error("--out must end with .gz: the combined model is written gzipped")
    first_model = M.load(args.first_model)
    second_model = M.load(args.second_model)
    first_set = set(args.regimes_from_first_model)
    try:
        combined = combine_genotyping_regimes(
            first_model, second_model, regimes_from_first_model=args.regimes_from_first_model)
    except ValueError as e:
        parser.error(str(e))
    with open(args.out, "wb") as f:
        f.write(M.gzipped_json(combined))
    written = M.load(args.out)
    for regime in features.GENOTYPING_REGIMES:
        from_first = regime in first_set
        assert written["genotyping_regimes"][regime] == (
            first_model if from_first else second_model)["genotyping_regimes"][regime]
        print("wrote %s: %s from %s" % (args.out, regime, args.first_model if from_first else args.second_model))


if __name__ == "__main__":
    main()
