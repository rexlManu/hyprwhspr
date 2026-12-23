"""Keep other applications from hearing the microphone during a recording.

Mutes every other app's capture stream, not the microphone itself, so
dictation still records. The sound server remembers a stream's mute per app:
a call that ends mid-recording would come back muted. Apps we muted therefore
stay on an "owed" list, kept on disk, until one of their streams is unmuted.
"""

import json
import os
import threading
from pathlib import Path

try:
    import pulsectl
    PULSECTL_AVAILABLE = True
except ImportError:
    PULSECTL_AVAILABLE = False

from audio_ducker import _pid_ancestry
from paths import MIC_ISOLATION_FILE

# PulseAudio's "not assigned" index
_UNSET = 0xFFFFFFFF

# How soon to look again at a stream that was not identifiable yet; backs off,
# because a stream without any source can stay that way
_RETRY_SECONDS = 0.02
_RETRY_MAX_SECONDS = 1.0


class MicIsolator:
    """Mutes other apps' capture streams between isolate() and release()."""

    def __init__(self, state_file: Path = MIC_ISOLATION_FILE):
        self._state_file = state_file
        self._lock = threading.Lock()
        self._active = False
        self._owed = set()  # app names we muted and still have to unmute
        self._watcher = None

    def start(self):
        """Load what a crashed run still owes and watch for new streams. Idempotent."""
        if not PULSECTL_AVAILABLE:
            print("[MIC_ISOLATION] pulsectl not available, microphone isolation disabled", flush=True)
            return
        with self._lock:
            if self._watcher is not None:
                return
            try:
                self._owed.update(json.loads(self._state_file.read_text()))
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError) as e:
                print(f"[MIC_ISOLATION] Could not read {self._state_file}: {e}", flush=True)
            self._watcher = threading.Thread(target=self._watch, daemon=True)
            self._watcher.start()

    def isolate(self) -> bool:
        """Mute other apps' capture streams, including ones that appear later."""
        self.start()
        with self._lock:
            self._active = True
        return self._sync_now()

    def release(self) -> bool:
        """Unmute what isolate() muted; streams already muted before stay muted."""
        with self._lock:
            self._active = False
            if not self._owed:
                return True
        return self._sync_now()

    def _sync_now(self) -> bool:
        if not PULSECTL_AVAILABLE:
            return False
        try:
            with pulsectl.Pulse('hyprwhspr-mic-isolation') as pulse:
                return self._sync(pulse)
        except Exception as e:
            print(f"[MIC_ISOLATION] Could not update capture streams: {e}", flush=True)
            return False

    def _sync(self, pulse) -> bool:
        """Bring every capture stream in line with the current state.

        False means it has to run again: a stream was not identifiable yet, or
        changing it failed.
        """
        with self._lock:
            if not self._active and not self._owed:
                return True
            # Streams first: a listed stream's client then normally exists
            streams = pulse.source_output_list()
            clients = {client.index: client for client in pulse.client_list()}
            monitors = {source.index for source in pulse.source_list()
                        if source.monitor_of_sink_name}
            ok = True
            settled = set()
            for stream in streams:
                # A stream shows up a few ms before its source and client do.
                # Judging it then would mute our own recording.
                if stream.source == _UNSET or (stream.client != _UNSET and stream.client not in clients):
                    ok = False
                    continue
                # Desktop-audio capture (screen recorders) never hears the mic
                if stream.source in monitors:
                    continue
                app = self._app_name(stream)
                mute = self._active and not self._is_own(stream, clients)
                if bool(stream.mute) == mute or (not mute and app not in self._owed):
                    continue
                try:
                    if mute and app not in self._owed:
                        # Record first: a crash after muting must stay repairable
                        self._owed.add(app)
                        self._save()
                    pulse.source_output_mute(stream.index, mute)
                    settled.add(app)
                    print(f"[MIC_ISOLATION] {'Muted' if mute else 'Unmuted'} {app}", flush=True)
                except Exception as e:  # e.g. the stream closed in between
                    ok = False
                    print(f"[MIC_ISOLATION] Could not change {app}: {e}", flush=True)
            if not self._active and settled:
                self._owed -= settled
                self._save()
            return ok

    @staticmethod
    def _is_own(stream, clients) -> bool:
        # PipeWire's ALSA streams carry the process ID only on their client
        client = clients.get(stream.client)
        pid = (stream.proplist.get('application.process.id')
               or (client and client.proplist.get('application.process.id')))
        try:
            pid = int(pid)
        except (TypeError, ValueError):
            return False
        return os.getpid() in _pid_ancestry(pid)

    @staticmethod
    def _app_name(stream) -> str:
        props = stream.proplist
        return (props.get('application.name') or props.get('application.process.binary')
                or props.get('node.name') or stream.name or 'unknown')

    def _save(self):
        """Call under _lock."""
        try:
            if self._owed:
                self._state_file.parent.mkdir(parents=True, exist_ok=True)
                self._state_file.write_text(json.dumps(sorted(self._owed)))
            else:
                self._state_file.unlink(missing_ok=True)
        except OSError as e:
            print(f"[MIC_ISOLATION] Could not save {self._state_file}: {e}", flush=True)

    def _watch(self):
        """Apply the current state to streams that appear or change (daemon thread)."""
        changed = False

        def on_event(_event):
            nonlocal changed
            changed = True
            raise pulsectl.PulseLoopStop

        while True:
            try:
                with pulsectl.Pulse('hyprwhspr-mic-isolation-watch') as pulse:
                    pulse.event_mask_set('source_output')
                    pulse.event_callback_set(on_event)
                    changed = True  # Catch up on whatever happened while disconnected
                    retry = None
                    while True:
                        if not changed:
                            pulse.event_listen(retry)
                        if changed or retry is None:
                            delay = _RETRY_SECONDS
                        else:
                            delay = min(retry * 2, _RETRY_MAX_SECONDS)
                        changed = False
                        retry = None if self._sync(pulse) else delay
            except Exception as e:
                print(f"[MIC_ISOLATION] Watcher lost the sound server, retrying: {e}", flush=True)
                threading.Event().wait(2)
