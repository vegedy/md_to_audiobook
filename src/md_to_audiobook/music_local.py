"""Stable Audio 3 Small-Music via its separately installed official CLI."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from md_to_audiobook.music import MUSIC_HELP, LocalMusicParameters, MusicRequest


class StableAudioBackend:
    def generate(self, request: MusicRequest) -> bytes:
        params = request.parameters
        if not isinstance(params, LocalMusicParameters):
            raise TypeError("Lokaler Musikrequest erforderlich.")
        # No model dependencies in the audiobook process, or simultaneous GPU
        # residency with XTTS. The user installs the upstream CLI separately.
        command = shutil.which("stable-audio")
        if command is None:
            raise RuntimeError(
                "Stable Audio 3 fehlt. Den offiziellen stable-audio-CLI-Befehl "
                "gemäß README separat installieren und zum PATH hinzufügen. "
                + MUSIC_HELP
            )
        try:
            with tempfile.TemporaryDirectory(prefix="md2audio-music-") as directory:
                path = Path(directory) / "motif.wav"
                subprocess.run(
                    [
                        command,
                        "--model",
                        params.model,
                        "--device",
                        params.device,
                        "--prompt",
                        request.prompt,
                        "--duration",
                        str(params.duration_seconds),
                        "--seed",
                        str(request.seed),
                        "--steps",
                        str(params.steps),
                        "--cfg-scale",
                        str(params.cfg_scale),
                        "--batch-size",
                        "1",
                        "--chunked-decode"
                        if params.chunked_decode
                        else "--no-chunked-decode",
                        *(["--no-half"] if params.device == "cpu" else []),
                        "--output",
                        str(path),
                    ],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    # The CLI may download public model weights, but never sends
                    # the prompt to an inference provider.
                    env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1"},
                )
                return path.read_bytes()
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError(
                "Lokale Musikgenerierung fehlgeschlagen. Installation, Modellzugriff "
                "und Rechengerät prüfen (bei GPU-Speicherproblemen --music-device cpu). "
                + MUSIC_HELP
            ) from None
