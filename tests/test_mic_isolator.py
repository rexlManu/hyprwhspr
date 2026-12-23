"""Microphone isolation: who gets muted, and that everyone gets unmuted again."""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'lib' / 'src'))

import mic_isolator
from mic_isolator import MicIsolator

MIC, MONITOR = 1, 2


def stream(index, app, mute=0, source=MIC, pid=None):
    # As on PipeWire: the process ID sits on the client, not on the stream
    return types.SimpleNamespace(index=index, name=app, mute=mute, source=source, client=index,
                                 pid=pid, proplist={'application.name': app})


class FakePulse:
    def __init__(self, *streams):
        self.streams = list(streams)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def source_list(self):
        return [types.SimpleNamespace(index=MIC, monitor_of_sink_name=None),
                types.SimpleNamespace(index=MONITOR, monitor_of_sink_name='speakers')]

    def client_list(self):
        return [types.SimpleNamespace(
                    index=s.client,
                    proplist={} if s.pid is None else {'application.process.id': str(s.pid)})
                for s in self.streams]

    def source_output_list(self):
        return list(self.streams)

    def source_output_mute(self, index, mute):
        next(s for s in self.streams if s.index == index).mute = int(mute)

    def muted(self):
        return {s.name for s in self.streams if s.mute}


class MicIsolatorTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / 'mic_isolation.json'
        self.pulse = FakePulse()
        fake = types.SimpleNamespace(Pulse=lambda name: self.pulse)
        for patch in (mock.patch.object(mic_isolator, 'pulsectl', fake, create=True),
                      mock.patch.object(mic_isolator, 'PULSECTL_AVAILABLE', True),
                      mock.patch.object(MicIsolator, '_watch')):
            patch.start()
            self.addCleanup(patch.stop)
        self.isolator = MicIsolator(self.state)

    def test_only_foreign_microphone_streams_are_muted_and_restored(self):
        self.pulse.streams = [
            stream(1, 'Discord'),
            stream(2, 'hyprwhspr', pid=os.getpid()),
            stream(3, 'OBS desktop audio', source=MONITOR),
            stream(4, 'Muted by user', mute=1),
        ]
        self.assertTrue(self.isolator.isolate())
        self.assertEqual(self.pulse.muted(), {'Discord', 'Muted by user'})
        self.assertTrue(self.isolator.release())
        self.assertEqual(self.pulse.muted(), {'Muted by user'})
        self.assertFalse(self.state.exists())

    def test_stream_opened_mid_recording_is_muted(self):
        self.isolator.isolate()
        self.pulse.streams = [stream(5, 'Discord')]
        self.isolator._sync(self.pulse)
        self.assertEqual(self.pulse.muted(), {'Discord'})

    def test_own_stream_is_not_judged_before_its_client_is_known(self):
        own = stream(6, 'python', pid=os.getpid())
        self.pulse.streams = [own]
        with mock.patch.object(self.pulse, 'client_list', return_value=[]):
            self.assertFalse(self.isolator.isolate())
        self.assertEqual(self.pulse.muted(), set())
        own.source = mic_isolator._UNSET
        self.assertFalse(self.isolator._sync(self.pulse))
        own.source = MIC
        self.assertTrue(self.isolator._sync(self.pulse))
        self.assertEqual(self.pulse.muted(), set())

    def test_call_left_mid_recording_is_unmuted_when_it_returns(self):
        self.pulse.streams = [stream(1, 'Discord')]
        self.isolator.isolate()
        self.pulse.streams = []
        self.isolator.release()
        self.pulse.streams = [stream(9, 'Discord', mute=1)]  # restored by the sound server
        self.isolator._sync(self.pulse)
        self.assertEqual(self.pulse.muted(), set())
        self.assertFalse(self.state.exists())

    def test_crash_while_recording_is_repaired_on_next_start(self):
        self.pulse.streams = [stream(1, 'Discord')]
        self.isolator.isolate()
        self.assertEqual(json.loads(self.state.read_text()), ['Discord'])
        restarted = MicIsolator(self.state)
        restarted.start()
        restarted._sync(self.pulse)
        self.assertEqual(self.pulse.muted(), set())


if __name__ == '__main__':
    unittest.main()
