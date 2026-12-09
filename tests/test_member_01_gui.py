import unittest
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from kbai.app.runtime import Application, SessionMemory
from kbai.app.chat import Conversation
from tests.test_member_01 import FixtureWorker


class WorkspaceViews(unittest.TestCase):
    def test_navigation_settings_chat_activity_and_clear(self):
        index = Mock()
        index.documents.return_value = []
        memory = SessionMemory()
        router = FixtureWorker("router", dict(route="clarify", needs_plan=False, needs_rewrite=False,
                               reason="Missing subject", clarification_question="Which policy?"))
        app = Application(index, memory, Conversation({"router": router}, memory, index))
        script = "from kbai.app.gui import render\nimport streamlit as st\nrender(lambda: st.session_state.fixture)"
        ui = AppTest.from_string(script)
        ui.session_state["fixture"] = app
        ui.run()
        self.assertEqual(ui.radio[0].value, "Chat")
        self.assertEqual(ui.chat_input[0].placeholder, "Ask a question")
        next(button for button in ui.button if button.label == "Manage documents").click().run()
        self.assertEqual(ui.title[0].value, "Knowledge Base")
        def visit(name):
            ui.radio[0].set_value(name).run()
            self.assertEqual(ui.radio[0].value, name)
            if name != "Chat":
                self.assertEqual(ui.title[0].value, name)
            self.assertFalse(ui.exception)
            self.assertFalse(ui.error)
        visit("Retrieval Settings")
        ui.number_input[1].set_value(90)
        ui.button[0].click().run()
        self.assertEqual(index.rebuild.call_args.args[0]["chunk_size"], 90)
        self.assertFalse(ui.error)
        self.assertEqual(ui.session_state["settings"]["chunk_size"], 90)
        ui.number_input[1].set_value(180)
        ui.button[0].click().run()
        self.assertEqual(ui.session_state["settings"]["chunk_size"], 180)
        visit("Chat")
        ui.chat_input[0].set_value("When?").run()
        self.assertEqual(ui.session_state["reply"]["text"], "Which policy?")
        visit("Sources")
        self.assertTrue(ui.info)
        visit("Agent Activity")
        self.assertTrue(ui.dataframe)
        visit("Evaluation")
        self.assertTrue(ui.button[0].disabled)
        visit("Chat")
        ui.button[1].click().run()
        self.assertEqual(memory.history(ui.session_state["session_id"]), [])
