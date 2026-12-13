import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest
from cascaded_bt_ucb import ArmConfig, TaintError, TaintPolicy, TaintScanner


class TaintTests(unittest.TestCase):
    def setUp(self):
        self.arms = [ArmConfig("local-fast", local=True), ArmConfig("cloud-general")]
        self.scanner = TaintScanner(TaintPolicy(["local-fast"]))

    def test_plain_text_is_clean(self):
        result = self.scanner.scan("Explain a sorting algorithm")
        self.assertFalse(result.tainted)
        self.assertEqual(result.findings, [])

    def test_private_key(self):
        self.assertTrue(self.scanner.scan("-----BEGIN PRIVATE KEY-----").tainted)

    def test_api_token(self):
        result = self.scanner.scan("token sk-example_123456789012")
        self.assertTrue(result.tainted)
        self.assertEqual(result.findings[0].kind, "api-token")

    def test_bearer_token(self):
        self.assertTrue(self.scanner.scan("Authorization: Bearer abcdefghijklmnop").tainted)

    def test_jwt(self):
        self.assertTrue(self.scanner.scan("eyJabcdefgh.eyJabcdefgh.eyJabcdefgh").tainted)

    def test_email(self):
        self.assertTrue(self.scanner.scan("contact person@example.org").tainted)

    def test_private_path(self):
        self.assertTrue(self.scanner.scan("read /home/alice/project.txt").tainted)

    def test_confidential_label(self):
        self.assertTrue(self.scanner.scan("confidential meeting notes").tainted)

    def test_custom_pattern(self):
        scanner = TaintScanner(TaintPolicy(["local-fast"], custom_patterns=[r"internal-id-\d+"]))
        self.assertTrue(scanner.scan("internal-id-123").tainted)

    def test_local_pin(self):
        result = self.scanner.scan("private repository export")
        arm = self.scanner.choose_arm(result, self.arms)
        self.assertEqual(arm.arm_id, "local-fast")

    def test_no_local_fails_closed(self):
        scanner = TaintScanner(TaintPolicy([]))
        result = scanner.scan("password: hidden")
        with self.assertRaises(TaintError):
            scanner.choose_arm(result, [ArmConfig("cloud-general")])

    def test_disabled_local_is_not_eligible(self):
        scanner = TaintScanner(TaintPolicy(["local-fast"]))
        result = scanner.scan("secret: hidden")
        with self.assertRaises(TaintError):
            scanner.choose_arm(result, [ArmConfig("local-fast", local=True, enabled=False)])

    def test_excerpt_is_bounded(self):
        result = self.scanner.scan("x " + "confidential " * 100)
        self.assertLessEqual(len(result.findings[0].excerpt), 48)


if __name__ == "__main__":
    unittest.main()
