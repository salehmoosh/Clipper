# Contributing to Clipper

Use a separate branch for each change. Include the command, expected behavior, and actual behavior when reporting a bug. Use synthetic text and media to reproduce issues.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B clipper.py validate config.example.json
```

For changes to rendering or transcription, run the pipeline on a short synthetic MP4 and describe the result in the pull request. Stage changed source files by name and review `git diff --cached` before committing. Keep recordings, rendered clips, transcripts, review reports, model files, and credentials local.

By submitting changes, you agree to license your contribution under Apache License 2.0 and confirm that you have the rights to submit it.
