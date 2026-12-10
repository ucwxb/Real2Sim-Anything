import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from r2s_newton.workflows import provider


class UsageTests(unittest.TestCase):
    def test_asset_retry_and_cache_cost(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "usage").mkdir()
            usage = {
                "input_tokens": 100,
                "output_tokens": 10,
                "total_tokens": 110,
                "input_tokens_details": {"cached_tokens": 60},
            }
            for i, (asset, receipt) in enumerate([(None, usage), ("cup", usage), ("cup", None)]):
                (root / "usage" / f"{i}.json").write_text(
                    json.dumps(
                        {
                            "stage": "assets",
                            "asset": asset,
                            "usage": receipt,
                        }
                    )
                )
            totals = provider.with_price(provider.stats(root), {"input": 4, "cached_input": 1, "output": 10})
            self.assertEqual(totals["assets"]["total_tokens"], 220)
            self.assertEqual(totals["assets"]["unknown_usage_calls"], 1)
            self.assertEqual(totals["assets"]["calls"], 3)
            self.assertAlmostEqual(totals["assets"]["known_cost_cny"], (80 * 4 + 120 + 20 * 10) / 1e6)
            self.assertEqual(totals["export"]["calls"], 0)
            self.assertEqual(
                provider.asset_stats(root)["cup"], {"known_tokens": 110, "unknown_usage_calls": 1, "calls": 2}
            )


if __name__ == "__main__":
    unittest.main()
