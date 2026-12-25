import tempfile
import unittest
from pathlib import Path
import numpy as np

from worker.pipeline.render import render_final_video
from worker.pipeline.scenes import render_scene_frame
from worker.pipeline.subtitles import (
    generate_srt_subtitles,
    generate_word_by_word_ass,
)


class Phase7CinematicTests(unittest.TestCase):
    def test_subject_driven_scene_rendering_and_motion(self):
        for subject in ("space", "ai_tech", "science", "history", "business", "storytelling"):
            f0 = render_scene_frame(
                width=540,
                height=960,
                scene_index=0,
                total_scenes=3,
                title=f"Test {subject}",
                visual_cue=f"Cinematic {subject} visual",
                progress_t=0.05,
                visual_subject=subject,
                show_presenter=False,
            )
            f1 = render_scene_frame(
                width=540,
                height=960,
                scene_index=0,
                total_scenes=3,
                title=f"Test {subject}",
                visual_cue=f"Cinematic {subject} visual",
                progress_t=0.75,
                visual_subject=subject,
                show_presenter=False,
            )
            self.assertEqual(f0.size, (540, 960))
            diff = float(np.mean(np.abs(np.asarray(f0, dtype=np.float32) - np.asarray(f1, dtype=np.float32))))
            self.assertGreater(diff, 0.25, f"Expected real frame motion for subject {subject}")

    def test_word_by_word_ass_and_none_caption_modes(self):
        scenes = [
            {
                "title": "Hook",
                "narrationText": "वॉयेजर अंतरिक्ष यान आज भी सिग्नल भेज रहा है",
                "subtitleText": "वॉयेजर अंतरिक्ष यान आज भी सिग्नल भेज रहा है",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ass_path = generate_word_by_word_ass(
                scenes=scenes,
                scene_durations=[6.0],
                output_path=tmp_dir / "caps.ass",
                width=1080,
                height=1920,
                caption_mode="word_by_word",
            )
            self.assertIsNotNone(ass_path)
            content = ass_path.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", content)
            self.assertIn("PlayResY: 1920", content)
            self.assertIn("Dialogue: 0,", content)
            self.assertIn("वॉयेजर", content)

            off_ass = generate_word_by_word_ass(
                scenes=scenes,
                scene_durations=[6.0],
                output_path=tmp_dir / "off.ass",
                caption_mode="none",
            )
            self.assertIsNone(off_ass)

            srt_off = generate_srt_subtitles(
                scenes=scenes,
                scene_durations=[6.0],
                output_path=tmp_dir / "off.srt",
                caption_mode="none",
            )
            self.assertEqual(srt_off.read_text(encoding="utf-8"), "")

    def test_render_rejects_non_portrait_or_low_res_shorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(ValueError):
                render_final_video(
                    scene_dirs=[],
                    scene_durations=[],
                    narration_wav=tmp_dir / "a.wav",
                    subtitle_srt=None,
                    output_mp4=tmp_dir / "out.mp4",
                    width=480,
                    height=854,
                    fps=30,
                    aspect_ratio="9:16",
                )


if __name__ == "__main__":
    unittest.main()
