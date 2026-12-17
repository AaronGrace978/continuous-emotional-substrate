"""The last observation must not influence rule selection."""
import json
import threading
import unittest
from http.client import HTTPConnection

from chat_server import Handler, ThreadingServer
from sequence_lab import compare, experiment


class SequenceTests(unittest.TestCase):
    def test_transfer_between_squares_and_distance(self):
        result = compare("0 1 4 9 16", "0, 4.905, 19.62, 44.145, 78.48")
        self.assertEqual(result["shared"], "quadratic")
        a, b = result["trials"]
        self.assertEqual((a["formula"], a["next"]), ("n²", "25"))
        self.assertEqual((b["formula"], b["next"]), ("4.905n²", "122.625"))

    def test_bad_holdout_withholds_extrapolation(self):
        result = compare("0 1 4 9 16", "0 1 4 9 17")
        self.assertIsNone(result["shared"])
        bad = result["trials"][1]
        self.assertEqual(bad["expected"], "16")
        self.assertIsNone(bad["next"])

    def test_other_rules_and_no_fit(self):
        self.assertEqual(experiment("7 7 7 7 7")["family"], "constant")
        self.assertEqual(experiment("0 0 0 0 0")["formula"], "0")
        self.assertEqual(experiment("3 1 -1 -3 -5")["next"], "−7")
        self.assertEqual(experiment("1 -.5 .25 -.125 .0625")["next"], "−0.03125")
        self.assertEqual(experiment("3 8 15 24 35")["formula"], "n² + 4n + 3")
        self.assertIsNone(experiment("1 4 7 19 52")["family"])
        self.assertIsNone(compare("1 2 3 4 5", "1 2 4 8 16")["shared"])

    def test_invalid_input(self):
        for bad in (None, [], "1 2 3 4", "1 2 3 4 NaN", "0 1 2 3 1e999", "1 " * 65):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                experiment(bad)

    def test_endpoint_without_a_model(self):
        server = ThreadingServer(("127.0.0.1", 0), Handler)
        server.mind = None
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        conn = HTTPConnection(*server.server_address, timeout=3)
        self.addCleanup(conn.close)
        body = json.dumps({"first": "1 2 3 4 5", "second": "3 6 9 12 15"})
        conn.request("POST", "/patterns/compare", body)
        reply = conn.getresponse()
        self.assertEqual(reply.status, 200)
        self.assertEqual(json.loads(reply.read())["shared"], "linear")
