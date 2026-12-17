"""Offline sequence routing, independent verification and persistent evidence."""

import json
import os
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import chat_server
from memory_store import MemoryStore
from model_bridge import LLMBridge
from sequence_chat import sequence_reply


PROMPT = (
    "I want you to investigate two seemingly unrelated phenomena. "
    "Phenomenon A: 1, 2, 5, 10, 17, 26 Phenomenon B: 4, 7, 16, 31, 52, 79 "
    "Discover the mathematical law governing each phenomenon. "
    "1. Identify their shared mathematical structure. "
    "2. Construct a mathematical transformation connecting A to B. "
    "3. Predict the next three observations for each. "
    "4. Identify what remains invariant under the transformation. "
    "5. Construct a continuous mathematical path between both phenomena. "
    "6. Design an experiment that could falsify your hypothesis. "
    "7. Remember your discoveries for future investigation. "
    "Distinguish mathematical evidence from speculation."
)


class SequenceChatTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(":memory:")
        self.addCleanup(self.store.close)

    def test_original_failure(self):
        reply = sequence_reply(PROMPT, self.store)
        for expected in ("A(n) = n² + 1", "B(n) = 3n² + 4", "B = 3A + 1",
                         "A(n + 1) = A(n) + (2n + 1)", "1, 3, 5, 7, 9",
                         "3, 9, 15, 21, 27", "37, 50, 65", "112, 151, 196",
                         "Invariant", "C(n, λ)", "held-out 79", "Local check #1"):
            self.assertIn(expected, reply)
        self.assertEqual(self.store.count(), 0)
        self.assertEqual(self.store.all_facts(), [])

    def test_symbolic_and_fraction_only_paths(self):
        try:
            import sympy  # noqa: F401
        except ImportError:
            pass
        else:
            self.assertIn("Both endpoints verified", sequence_reply(PROMPT))
        with patch.dict(sys.modules, {"sympy": None}):
            answer = sequence_reply(PROMPT)
            self.assertIn("B = 3A + 1", answer)
            self.assertNotIn("Symbolic check", answer)

    def test_new_evidence_cannot_rewrite_a_forecast(self):
        original = sequence_reply(PROMPT, self.store)
        rejected = sequence_reply("Test next: 37, 111", self.store)
        self.assertIn("Predicted 112, observed 111", rejected)
        self.assertNotIn("Local check #", rejected)
        self.assertEqual(sequence_reply("Recall the last sequence comparison", self.store), original)
        advanced = sequence_reply("Test next: 37, 112", self.store)
        self.assertIn("151, 196, 247", advanced)
        self.assertIn("Local check #2", advanced)
        self.assertEqual(sequence_reply("Recall sequence #1", self.store), original)
        self.assertEqual(len(sequence_reply("List sequence checks", self.store).splitlines()), 2)

    def test_recheck_ignores_old_assistant_math(self):
        turns = [{"role": "user", "content": PROMPT},
                 {"role": "assistant", "content": "A: 1 3 5 7 9 B: 1 2 3 4 5"}]
        self.assertIn("B = 3A + 1", sequence_reply("Recheck both sequences", self.store, turns))
        turns.append({"role": "user", "content": PROMPT.replace("52, 79", "52, 78")})
        self.assertIn("observed 78", sequence_reply("Recheck the previous pair", self.store, turns))
        self.assertIn("held-out 79", sequence_reply("Recall sequence #1", self.store))

    def test_no_pattern_and_no_affine_mapping(self):
        failed = sequence_reply("Sequence: 1 3 7 8 12 15", self.store)
        self.assertIn("Forecast withheld", failed)
        self.assertIn("No verified", sequence_reply("List sequence checks", self.store))
        self.assertIn("No single", sequence_reply("A: 0 1 2 3 4 B: 0 1 4 9 16"))
        self.assertIn("No function", sequence_reply("A: 1 1 1 1 1 B: 0 1 4 9 16"))
        self.assertIn("different lengths", sequence_reply("A: 0 1 2 3 4 B: 0 1 2 3 4 5"))

    def test_formats_and_prose(self):
        for question in ("How are you?", "Plan A: meet at noon. Plan B: leave.",
                         "Vitamin B: 12", "Compare A: 3 and B: 7", "A = 2 and B = 3"):
            self.assertIsNone(sequence_reply(question))
        for pair in ("A: [0,1,2,3,4]\nB: [9,7,5,3,1]",
                     "Series A: 0 1 2 3 4, Series B: 9 7 5 3 1",
                     "**A:** 0 1 2 3 4 and **B:** 9 7 5 3 1 1. Identify the rule"):
            self.assertIn("B = −2A + 9", sequence_reply(pair))
        self.assertIn("geometric", sequence_reply("Sequence: 1, .5, .25, .125, .0625"))
        self.assertIn("linear", sequence_reply("Sequence: −5 −3 −1 1 3"))

    def test_reject_partial_and_oversized_inputs(self):
        for msg in ("Sequence: 0 1 2 3 4e3", "Sequence: 0 1 2 3 4, NaN",
                    "Sequence: 1 2 3 4 5 NaN", "Sequence: 1 2 3 4 5 and 7",
                    "Sequence: [1 2 3 4 5", "Sequence: " + "1 " * 65,
                    "A: 0 1 2 3 4 B: 1, 2"):
            self.assertNotIn("Forecast under", sequence_reply(msg))
        self.assertIn("no saved", sequence_reply("Recall the last sequence", self.store))

    def test_bounded_history(self):
        for start in range(17):
            series = " ".join(str(start + i) for i in range(5))
            sequence_reply("Sequence: " + series, self.store)
        self.assertEqual(len(sequence_reply("List sequence checks", self.store).splitlines()), 16)
        self.assertIn("No saved", sequence_reply("Recall sequence #1", self.store))
        self.assertIn("#17", sequence_reply("Recall sequence #17", self.store))

    def test_cli_routes_before_provider(self):
        bridge = LLMBridge()
        with patch.object(bridge.settings, "complete", side_effect=AssertionError("provider called")):
            bridge.active_provider = "remote"
            self.assertIn("B = 3A + 1", bridge.generate_response("", PROMPT, None))


class DesktopChatTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enter_patch(patch.dict(os.environ, CHRONOSOUL_EMBEDDER="hash"))
        self.enter_patch(patch.multiple(chat_server, STATE_PATH=root / "state.json",
                                        TRANSCRIPT_PATH=root / "journal.json",
                                        SETTINGS_PATH=root / "voice.json"))

    def enter_patch(self, context):
        context.start()
        self.addCleanup(context.stop)

    def test_desktop_api_voice_unavailable_and_restart(self):
        mind = chat_server.Mind()
        server = chat_server.ThreadingServer(("127.0.0.1", 0), chat_server.Handler)
        server.mind = mind
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        conn = HTTPConnection(*server.server_address, timeout=5)
        self.addCleanup(conn.close)

        def chat(message):
            conn.request("POST", "/chat", json.dumps({"message": message}))
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            events = [json.loads(line) for line in response.read().splitlines()]
            conn.close()
            self.assertEqual(events[-1]["source"], "sequence_lab")
            self.assertEqual(events[-1]["reply"], events[0]["text"])
            return events[-1]["reply"]

        original = chat(PROMPT)
        self.assertEqual(mind.transcript[-1]["content"], original)
        self.assertIn("112, 151, 196", original)
        mind.close_journal()
        mind.engine.store.close()
        server.mind = chat_server.Mind()
        self.addCleanup(server.mind.engine.store.close)
        self.assertEqual(server.mind.transcript, [])
        self.assertEqual(chat("Recall sequence #1"), original)

    def test_remote_routing_and_ordinary_chat(self):
        mind = chat_server.Mind()
        self.addCleanup(mind.engine.store.close)
        mind.model_info["status"] = "ready"

        def ordinary(*args):
            yield {"type": "token", "text": "Hello!"}
            return "Hello!"

        with patch.object(mind.voice, "uses_remote", return_value=True), \
                patch.object(mind.voice, "annotate"), \
                patch.object(mind, "_chat_remote", side_effect=ordinary) as remote:
            self.assertIn("B = 3A + 1", list(mind.chat(PROMPT))[-1]["reply"])
            remote.assert_not_called()
            self.assertEqual(list(mind.chat("Hello"))[-1]["reply"], "Hello!")
            remote.assert_called_once()
