"""`validate --check artifacts`: every results path a report cites exists, and every cited video decodes whole.

A video in `<run>/video/` of a re-execution (`<run>/reexecution.json`) must also reproduce its episode: no
override, and every entry of its `final_hole_absolute_difference` (missing and over-excavated volume, spoil
and other-ground mass) below 1e-12. A cited path is a backticked `results/earth_hole/...` string. Braces list alternatives (`a/{b,c}.png`) and
glob characters match files; a path with `<...>` is a template the text explains, and is not checked.
"""
import itertools
import json
import re
from pathlib import Path

from newton_demo.common import ROOT, write_json


def expand(pattern, root):
    """`a/{b,c}/*.png` -> {each brace alternative: the files it names under root}."""
    parts = re.split(r"\{([^}]*)\}", pattern)
    choices = [[part] if i % 2 == 0 else part.split(",") for i, part in enumerate(parts)]
    names = ["".join(combination) for combination in itertools.product(*choices)]
    return {name: sorted(root.glob(name)) if any(c in name for c in "*?[") else [root/name] if (root/name).exists() else []
            for name in names}


def check_artifacts(document, output, root=ROOT):
    import imageio_ffmpeg
    from newton_demo.earth_articulated.deliver import decoded_frames
    root, output = Path(root), Path(output)
    cited = sorted(set(re.findall(r"`(results/earth_hole/[^`\s]+)`", Path(document).read_text())))
    matched = {}
    for pattern in cited:
        if "<" not in pattern:
            for name, files in expand(pattern, root).items():
                matched[name] = [str(path.relative_to(root)) for path in files]
    missing = sorted(name for name, files in matched.items() if not files)
    videos = []
    for name in sorted({f for files in matched.values() for f in files if f.endswith(".mp4")}):
        path = root/name
        record = next((path.parent/n for n in ("recording.json", "episode_recording.json") if (path.parent/n).exists()), None)
        expected = json.loads(record.read_text())["frames"] if record else None
        decoded = decoded_frames(imageio_ffmpeg.get_ffmpeg_exe(), path)
        video = {"video": name, "frames_recorded": expected, "frames_decoded": decoded, "whole": decoded == expected}
        source = path.parent.parent/"reexecution.json"
        if path.parent.name == "video" and source.exists():
            reexecution = json.loads(source.read_text())
            largest = max(reexecution["final_hole_absolute_difference"].values())
            video.update(reexecution_largest_difference=largest,
                         reproduces_episode=reexecution["override"] is None and largest < 1e-12)
        videos.append(video)
    checks = {"cited_paths_exist": not missing, "cited_videos_decode_whole": all(v["whole"] for v in videos),
              "recorded_videos_reproduce_episodes": all(v.get("reproduces_episode", True) for v in videos)}
    result = {"check": "artifacts", "document": str(document), "passed": all(checks.values()), "checks": checks,
              "patterns": len(matched), "files": sum(len(f) for f in matched.values()), "missing_patterns": missing,
              "videos": videos, "matched": matched}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"artifacts.json", result)
    return result
