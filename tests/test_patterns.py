"""Offline regression tests for the continuous substrate and desktop clock."""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chat_server import DesktopSubstrate
from memory_store import Embedder
from substrate import ContinuousSubstrate, KIND_DAYDREAM, KIND_SYSTEM, fact_slot


class PatternTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "test.json")
        self.engine = self.open()

    def open(self):
        engine = ContinuousSubstrate(self.path, embedder=Embedder("hash"))
        self.addCleanup(engine.store.close)
        return engine

    def say(self, text, reply=""):
        return self.engine.store_memory(f"User said: {text} | I replied: {reply}", 0, 0)

    def train(self):
        self.say("orchids")
        ids = [self.say("deck portal").id, self.say("deck portal").id]
        self.engine._daydream_cycle()
        p = self.engine.pattern_snapshot()["pending"]
        self.assertEqual((p["cue"], p["target"]), ("deck", "portal"))
        self.assertEqual(p["sources"], ids)
        return p

    def test_future_only_and_restart(self):
        p = self.train()
        for _ in range(3):
            self.engine._daydream_cycle()
        self.assertEqual(self.engine.total_memories(), 3)
        self.assertEqual(self.engine.pattern_snapshot()["pending"], p)
        self.assertFalse(self.engine.store.all_facts())
        self.engine.save_state()
        self.engine = self.open()
        self.assertEqual(self.engine.pattern_snapshot()["pending"], p)
        self.say("deck portal")
        self.say("deck")
        self.assertEqual(self.engine.pattern_snapshot()["hits"], 1)
        self.assertEqual(self.open().pattern_snapshot()["misses"], 0)

    def test_miss_ignores_assistant_system_and_reflections(self):
        self.train()
        for kind in (KIND_SYSTEM, KIND_DAYDREAM):
            self.engine.store_memory("deck portal", 0, 0, kind=kind)
        self.say("orchids", "deck portal")
        self.assertEqual(self.engine.pattern_snapshot()["pending"]["remaining"], 11)
        mid = self.say("deck", "portal").id
        state = self.engine.pattern_snapshot()
        self.assertEqual((state["hits"], state["misses"]), (0, 1))
        self.assertEqual(state["last"]["checked_on"], mid)
        self.assertIsNone(state["pending"])

    def test_expiration_unscored(self):
        self.train()
        for _ in range(12):
            self.say("orchids")
        report = self.engine.pattern_snapshot()
        self.assertEqual(report["last"]["outcome"], "expired")
        self.assertEqual(report["hits"] + report["misses"], 0)

    def test_constant_partner_is_not_a_signal(self):
        for msg in ["always", "always portal", "always portal"]:
            self.say(msg, "deck")
        self.engine._daydream_cycle()
        self.assertIsNone(self.engine.pattern_snapshot()["pending"])

    def test_history_bounded_across_cold_tier_and_restart(self):
        self.engine.MEMORY_LIMIT = 2
        for _ in range(67):
            self.say("orchids")
        self.say("deck portal")
        self.say("deck portal")
        self.engine = self.open()
        self.engine._daydream_cycle()
        self.assertEqual(self.engine.pattern_snapshot()["pending"]["sample"], 64)

    def test_curiosity_novelty_repeat_and_relaxation(self):
        self.say("orchids")
        first = self.engine.affect.curiosity
        self.say("orchids")
        self.assertLess(self.engine.affect.curiosity, first)
        self.engine.affect.curiosity = 0.9
        self.engine._settle_curiosity(300)
        self.assertAlmostEqual(self.engine.affect.curiosity, 0.7)
        with patch.dict(os.environ, CHRONOSOUL_EMBEDDER="hash"):
            desktop = DesktopSubstrate(self.path)
            self.addCleanup(desktop.store.close)
            desktop.affect.curiosity = 0.9
            desktop.catch_up(300)
            self.assertAlmostEqual(desktop.affect.curiosity, 0.7)

    def test_correction_and_reversion_with_identical_vectors(self):
        with patch.object(self.engine.embedder, "encode_one",
                          return_value=np.array([1, 0], dtype=np.float32)):
            for color in ["blue", "green", "blue"]:
                self.say(f"My favorite color is {color}.")
                self.say("ok")
                self.engine.consolidate_once()
                latest = f"User: My favorite color is {color}."
                self.assertEqual(self.engine.recall_facts("favorite color"), [latest])
                self.assertEqual(self.engine.get_biography(), latest)
            self.assertEqual(len(self.engine.store.all_facts()), 2)

    def test_same_batch_and_unrelated_facts(self):
        self.say("My name is Alex.")
        self.say("My name is Ada.")
        self.say("My favorite color is green.")
        self.engine.consolidate_once()
        bio = self.engine.get_biography()
        self.assertNotIn("Alex", bio)
        self.assertIn("Ada", bio)
        self.assertIn("green", bio)
        self.assertIsNone(fact_slot("My name is not Alex."))
        self.assertIsNone(fact_slot("My dog is Rex."))
        self.assertEqual(fact_slot("The user's favourite color is red."), "favorite color")

    def test_number_change_is_not_discarded(self):
        with patch.object(self.engine.embedder, "encode_one",
                          return_value=np.array([1, 0], dtype=np.float32)):
            for n in [12, 16, 16]:
                self.say(f"I have {n} GB of memory.")
            self.engine.consolidate_once()
            self.assertEqual(len(self.engine.store.all_facts()), 2)
