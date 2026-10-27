"""Verify same-host seed matching without requiring cross-host CPU bit patterns."""
import unittest
from unittest.mock import patch

import torch

from configs import all_configs
from distribution import LMDistribution
from experiments.true_target import initialization


class InitializationTest(unittest.TestCase):
    def test_roundoff_tolerance_does_not_accept_meaningful_weight_changes(self):
        reference = {"weight": torch.tensor([.05, -.07, .1, -.12])}
        rounded = {"weight": torch.nextafter(reference["weight"], torch.full((4,), float("inf")))}
        result = initialization.compare_initial_states(rounded, reference)
        self.assertGreater(result["max_absolute_error"], 0.)
        self.assertLessEqual(result["max_normalized_error"], 1.)
        with self.assertRaises(AssertionError):
            initialization.compare_initial_states({"weight": reference["weight"] + .001}, reference)

    def test_same_worker_replay_rng_preservation_and_wrong_seed_rejection(self):
        torch.set_num_threads(2)
        proof = initialization.initialization_proof()
        proof = dict(proof, state_sha256="a different audit CPU's fingerprint")
        config = all_configs["d8"]
        try:
            all_configs["d8"] = type(config).from_dict(proof["teacher_initial_config"])
            student = LMDistribution("d8")
            student.distribution_init(device="cpu", seed=42, precision="mp")
            actual = initialization.state_digest(student)
            rng = torch.get_rng_state().clone()
            with patch.object(initialization, "initialization_proof", return_value=proof):
                record = initialization.verify_student_initialization(student)
                initialization.validate_initialization_record(record)
            self.assertEqual(record["state_sha256"], actual)
            self.assertEqual(record["same_host_reference_sha256"], actual)
            self.assertNotEqual(record["audit_state_sha256"], actual)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(initialization.state_digest(student), actual)
            wrong_seed = LMDistribution("d8")
            wrong_seed.distribution_init(device="cpu", seed=123, precision="mp")
            with patch.object(initialization, "initialization_proof", return_value=proof):
                with self.assertRaisesRegex(RuntimeError, "initialization mismatch"):
                    initialization.verify_student_initialization(wrong_seed)
        finally:
            all_configs["d8"] = config


if __name__ == "__main__":
    unittest.main()
