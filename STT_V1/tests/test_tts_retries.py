import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from audio_preparation import download_speech, SpeechServiceError


class NoAudioReceived(Exception):
    pass


class RetryTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, failures, expected_success):
        calls = []

        class Communicate:
            def __init__(self, text, voice, rate, max_retries=2):
                calls.append(max_retries)

            async def save(self, path):
                Path(path).write_bytes(b'partial' if len(calls) <= failures else b'complete')
                if len(calls) <= failures:
                    raise NoAudioReceived('Service disconnected')

        exceptions = types.ModuleType('edge_tts.exceptions')
        exceptions.NoAudioReceived = NoAudioReceived
        edge = types.ModuleType('edge_tts')
        edge.Communicate = Communicate
        edge.exceptions = exceptions
        aiohttp = types.ModuleType('aiohttp')
        aiohttp.ClientError = type('ClientError', (Exception,), {})
        config = {'rate': '+0%', 'timeout_seconds': 1, 'attempts': 2, 'retry_delay_seconds': 0}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'audio.mp3'
            with patch.dict(sys.modules, {'edge_tts': edge, 'edge_tts.exceptions': exceptions, 'aiohttp': aiohttp}):
                if expected_success:
                    await download_speech('test', 'voice', target, config)
                    self.assertEqual(target.read_bytes(), b'complete')
                    self.assertEqual(list(Path(directory).iterdir()), [target])
                else:
                    with self.assertRaises(SpeechServiceError):
                        await download_speech('test', 'voice', target, config)
                    self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(calls, [0, 0])

    async def test_retry_discards_truncated_attempt(self):
        await self.run_case(1, True)

    async def test_exhaustion_leaves_no_blocking_output(self):
        await self.run_case(2, False)


if __name__ == '__main__':
    unittest.main()
