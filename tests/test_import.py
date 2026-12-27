import subprocess
import sys
import textwrap


def test_import_without_loading_tts(tmp_path):
    """Import the installed package and both scripts without starting synthesis."""
    code = textwrap.dedent(
        """
        import sys

        import md_to_audiobook
        import md_to_audiobook.markdown
        import md_to_audiobook.text
        import md_to_audiobook.cli
        import md_to_audiobook.synthesis
        import md_to_audiobook.pipeline
        import md_to_audiobook.md_to_wav
        import md_to_audiobook.wav_to_mp3

        assert "torch" not in sys.modules
        assert "TTS" not in sys.modules
        assert "google.cloud.texttospeech" not in sys.modules
        assert "google.auth" not in sys.modules
        assert "stable_audio_3" not in sys.modules
        """
    )

    subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())
