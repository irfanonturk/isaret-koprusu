"""Only the observed Windows close callback is filtered; all other errors remain."""

import asyncio
import unittest
from unittest.mock import Mock

from isaret_koprusu.presentation.web.loop_errors import handle_client_disconnects


class LoopErrorTests(unittest.TestCase):
    def test_unrelated_failures_forward_and_previous_handler_is_restored(self):
        loop = asyncio.new_event_loop()
        previous = Mock()
        loop.set_exception_handler(previous)
        try:
            with handle_client_disconnects(loop):
                handler = loop.get_exception_handler()
                error = ConnectionResetError("closed")
                error.winerror = 10054
                expected = {
                    "exception": error,
                    "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
                }
                handler(loop, expected)
                previous.assert_not_called()
                context = {"exception": error, "message": "An actual application operation failed"}
                handler(loop, context)
                previous.assert_called_once_with(loop, context)
                handler(
                    loop,
                    {"exception": RuntimeError("model failure"), "message": expected["message"]},
                )
                self.assertEqual(previous.call_count, 2)
            self.assertIs(loop.get_exception_handler(), previous)
        finally:
            loop.close()

    def test_default_logging_is_preserved_and_restore_runs_on_failure(self):
        loop = asyncio.new_event_loop()
        loop.default_exception_handler = Mock()
        try:
            with self.assertRaises(ValueError), handle_client_disconnects(loop):
                context = {"exception": ValueError("bad state"), "message": "unexpected"}
                loop.get_exception_handler()(loop, context)
                loop.default_exception_handler.assert_called_once_with(context)
                raise ValueError("exit")
            self.assertIsNone(loop.get_exception_handler())
        finally:
            loop.close()
