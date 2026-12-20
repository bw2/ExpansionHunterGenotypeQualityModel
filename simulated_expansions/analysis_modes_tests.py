import unittest

import dataset
from simulated_expansions import analysis_modes


class TableLabelTest(unittest.TestCase):
    def test_the_training_mode_keeps_the_original_names_and_other_modes_get_their_own(self):
        self.assertEqual(analysis_modes.table_label("HG00408_spiked_7", "optimized-streaming"), "HG00408_spiked_7")
        self.assertEqual(analysis_modes.table_label("HG00408_spiked_7", "seeking"), "HG00408_spiked_1000007")
        self.assertTrue(dataset.is_spiked_sample(analysis_modes.table_label("HG00408_spiked_7", "seeking")))

    def test_table_labels_names_the_samples_parquet_in_every_mode(self):
        self.assertEqual(analysis_modes.table_labels("HG00408_spiked_7"),
                         ["HG00408_spiked_7", "HG00408_spiked_1000007"])


if __name__ == "__main__":
    unittest.main()
