"""Linux terminal regression tests for byte-wise erase and malformed input."""
import os
import pty
import sys
import termios
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'board' / 'cli'))
import c7x_llm as cli


class TerminalTests(unittest.TestCase):
    def test_invalid_bytes(self):
        for b in (0xc3, 0xc5):
            with self.assertRaisesRegex(cli.Error, 'UTF-8'):
                cli.check_prompt(bytes([b]).decode('utf8', 'surrogateescape'))

    def test_erase_and_retry(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        stream = os.fdopen(slave, encoding='utf8', errors='surrogateescape')
        self.addCleanup(stream.close)
        attrs = termios.tcgetattr(slave)
        attrs[0] &= ~0x4000
        attrs[3] |= termios.ICANON
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        erase = attrs[6][termios.VERASE]

        def send_line(label):
            os.write(master, next(lines) + b'\n')
            return stream.readline().rstrip('\n')

        lines = iter([b'\xc5', 'ş'.encode() + erase + b'selam', 'yok bir şey yazma'.encode()])
        with patch.object(sys, 'stdin', stream), patch('builtins.input', send_line):
            with self.assertRaises(cli.Error):
                cli.read_prompt('')
            self.assertEqual(termios.tcgetattr(slave), attrs)
            self.assertEqual(cli.read_prompt(''), 'selam')
            self.assertEqual(cli.read_prompt(''), 'yok bir şey yazma')
            self.assertEqual(termios.tcgetattr(slave), attrs)
