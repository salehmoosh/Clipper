# Legacy Lacy clipping scripts

Archived from the original November 2026 Lacy clipping workflow for historical reference. The files in `scripts/` are preserved from the local project, not adapted to the current Clipper CLI or Clipper Studio.

- `make_reel.py`: original vertical Reel rendering and subtitle formatting.
- `build_caption_manifest.py`: prepares a caption/editorial manifest for a specific historical batch.
- `export_remaining.py`: renders remaining eligible candidates and checkpoints completed outputs.
- `rename_captioned_clips.py`: transactional renaming of exports using the caption manifest.

These scripts assume the former `~/Lacy-AI-Clipper` layout, original ranked/transcript data, and specific historical selection rules. Some run their main logic at import time or write files. Do not run or import them against a current project without reviewing and adapting their paths and behavior. They are not runtime dependencies of Clipper Studio or the current Clipper engine.

No footage, transcripts, exported media, models, or credentials are included in this archive. Use the current repository's documented workflow for new projects.
