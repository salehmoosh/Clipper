# Clipper

Clipper turns a local MP4 or a public Twitch VOD into a ranked shortlist and captioned vertical clips. It uses whisper.cpp for English transcription, lightweight dialogue and audiovisual heuristics for ranking, and FFmpeg for rendering. The default workflow runs locally after you obtain the model and any VOD.

## Install on Apple Silicon

Install [Homebrew](https://brew.sh/) and run:

```sh
brew install python ffmpeg-full whisper.cpp
export PATH="$(brew --prefix ffmpeg-full)/bin:$PATH"
```

For Twitch input, also run `brew install yt-dlp`. Keep FFmpeg, FFprobe, and `whisper-cli` on your PATH. Check that `ffmpeg -filters` lists `ass` and `ffmpeg -encoders` lists `libx264`.

On Linux, install Python 3.9+, FFmpeg with libass and libx264, and build or install [whisper.cpp](https://github.com/ggml-org/whisper.cpp). The pipeline uses POSIX file locks. Native Windows is unsupported. Python dependencies are from the standard library.

From the Clipper directory, download a Whisper English model:

```sh
mkdir -p input models
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin -o models/ggml-base.en.bin
cp config.example.json config.json
```

## Run your first job

Put your MP4 in `input/recording.mp4`, or edit `source` in `config.json` to point to it. For Twitch, set `source` to the public VOD URL in the form `https://www.twitch.tv/videos/<id>`. Use recordings you have permission to download and edit. The downloader uses public access and ignores local yt-dlp configuration.

```sh
python3 clipper.py validate config.json
python3 clipper.py run config.json
```

Relative paths resolve from the config file. Validation checks configuration structure, and the run checks input files and dependencies as it uses them. Set `cpu` to `false` to try the Whisper GPU backend, such as Metal. Set `limit` to the maximum number of clips to render. Choose a dedicated output folder for each source. Rerun with the same config to resume from validated transcription, analysis and render checkpoints.

Open `runs/example/integration/report.html` for the ranked shortlist and `runs/example/clips/` for captioned MP4s and ASS subtitle files. Transcripts, intermediate audio, previews and reports also stay inside the output folder. Each stage has its own `--help`:

```sh
python3 scripts/transcribe.py --help
python3 -m highlights --help
python3 -m highlights.audiovisual --help
python3 -m highlights.integration --help
python3 scripts/batch_reels.py --help
```

## Limitations

Scores estimate editing potential from English dialogue and audiovisual cues. They do not predict virality or measure audience reaction. Captions approximate timing within Whisper segments. Review clip boundaries, captions, and on-screen and spoken details before sharing. Reports may contain raw transcript excerpts and previews. The default pipeline uses no paid API. Standalone discovery can optionally rerank via an OpenAI-compatible endpoint. Only enable this when you intend to send transcript excerpts to that service.

The source needs video and a first audio track aligned to its duration. If FFprobe reports mismatched coverage, create a new MP4 with aligned tracks before running Clipper. Twitch availability and downloadable formats depend on Twitch and yt-dlp. A run can produce zero clips when no eligible candidates meet the selection rules.

## License

Clipper source, documentation, and example configuration are available under the [Apache License 2.0](LICENSE). External programs and separately downloaded models retain their own licenses.
