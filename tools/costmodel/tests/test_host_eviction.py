import gc
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from costmodel import native
from costmodel._capacity import Budget
from costmodel.extraction import ModelExtractor
from tests.modules.backends.test_extraction import PROJECTION


class HostEvictionTest(unittest.TestCase):
    def test_top_level_reservation_stops_after_reclaiming_enough(self):
        extractor = ModelExtractor()
        self.addCleanup(setattr, Budget, "cache", Budget.cache)
        Budget.cache = extractor._cache
        with TemporaryDirectory() as directory:
            source = Path(directory, "model.py")
            source.write_text(PROJECTION, encoding="utf-8")
            for width in (4, 8, 16):
                extractor.extract(source, {"width": width})
            gc.collect()
            self.assertEqual(len(extractor._cache), 3)
            limit, live, pending, _ = native._host_usage()
            held = native._hold(limit - live - pending + 1)
            self.assertEqual(len(extractor._cache), 2)
            del held
            self.assertLess(native._host_usage()[1], live)
            self.assertEqual(native._host_usage()[2], pending)

            if hasattr(native, "_convert_reserved"):
                calls = []

                def convert():
                    calls.append(len(extractor._cache))
                    raise MemoryError("from callback")

                limit, live, pending, _ = native._host_usage()
                with self.assertRaisesRegex(MemoryError, "from callback"):
                    native._convert_reserved(limit - live - pending + 1, convert)
                self.assertEqual(calls, [1])
                self.assertEqual(len(extractor._cache), 1)
                self.assertEqual(native._host_usage()[2], pending)
