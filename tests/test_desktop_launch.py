"""Dependency-free checks for the shared desktop launcher."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from app import desktop_launch


class DesktopLaunchTests(unittest.TestCase):
    def test_health_requires_workbench_status_and_pid(self):
        with mock.patch.object(desktop_launch.http.client, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            for body in (b"hello", b'{"status":"ok"}', b'{"status":"ok","pid":false}'):
                with self.subTest(body=body):
                    response.read.return_value = body
                    self.assertFalse(desktop_launch.is_server_alive())
            response.read.return_value = b'{"status":"ok","pid":42}'
            self.assertTrue(desktop_launch.is_server_alive())

    def test_backend_exit_reports_log_without_waiting_for_deadline(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(
            desktop_launch.subprocess, "Popen"
        ) as popen, mock.patch.object(desktop_launch, "is_server_alive", return_value=False):
            popen.return_value.poll.return_value = 2
            with self.assertRaisesRegex(RuntimeError, "2.*\\n.*server.log"):
                desktop_launch.start_server(Path(temp), Path("python"))
            args = popen.call_args.args[0]
            self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
            popen.return_value.terminate.assert_not_called()

    def test_startup_timeout_terminates_the_child(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(
            desktop_launch.subprocess, "Popen"
        ) as popen, mock.patch.object(desktop_launch, "STARTUP_TIMEOUT", 0):
            with self.assertRaisesRegex(RuntimeError, "server.log"):
                desktop_launch.start_server(Path(temp), Path("python"))
            popen.return_value.terminate.assert_called_once()

    def test_existing_server_reused_when_app_browser_cannot_start(self):
        show_error = mock.Mock()
        with mock.patch.object(desktop_launch, "is_server_alive", return_value=True), mock.patch.object(
            desktop_launch, "start_server"
        ) as start_server, mock.patch.object(
            desktop_launch.subprocess, "Popen", side_effect=FileNotFoundError
        ), mock.patch.object(desktop_launch.webbrowser, "open", return_value=True) as open_default:
            self.assertEqual(desktop_launch.launch(Path.cwd(), Path("python"), "missing-browser", show_error), 0)
        open_default.assert_called_once_with(desktop_launch.URL)
        start_server.assert_not_called()
        show_error.assert_not_called()
