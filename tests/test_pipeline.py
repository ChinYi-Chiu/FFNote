import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from core.corrector import validate_correction
from core.pipeline import OFFLINE, Pipeline, Settings
from core.transcript import timestamp


class PipelineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.p = Pipeline(Path(folder.name))
        self.url = "https://www.youtube.com/watch?v=test"
        self.options = Settings(model="one", target="英文")
        self.warn = Mock()
        self.segments = [
            {"id": 1, "start": 0, "end": 0.704, "text": "第二集"},
            {"id": 2, "start": 0.704, "end": 3.201, "text": "早餐店的必点向目"},
            {"id": 3, "start": 3.201, "end": 4.7, "text": "抹茶、加蛋"},
        ]
        self.download = self.mock(
            "core.pipeline.download_youtube_audio", {"id": "id", "source_file": "src"}
        )
        self.wav = self.mock("core.pipeline.convert_to_wav", "audio.wav")
        self.whisper = self.mock("core.pipeline.run_transcription", (self.segments, None))
        self.models = self.mock("core.pipeline.get_ollama_models", ["one", "two"])
        self.correct = self.mock("core.corrector.request_corrections", None)
        self.correct.side_effect = lambda cues, *args: {
            key: text.replace("向目", "項目") for key, text in cues.items()
        }
        self.summary = self.mock("core.pipeline.notes", "notes")
        self.mock("core.pipeline.translate_batch", {})
        self.translate = self.mock("core.pipeline.translate", None)
        self.translate.side_effect = lambda text, *args: "EN " + text

    def mock(self, name, result):
        patcher = patch(name, return_value=result)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def run_pipeline(self, **kwargs):
        self.p.run(self.url, "small", replace(self.options, **kwargs), Mock(), self.warn)

    def test_integrate_only(self):
        self.run_pipeline()
        details = "# 🧩 分段詳細筆記\n\n#### ⏱️ [0.0s - 1.0s] Chunk 1\n- 早餐\n\n#### ⏱️ [1.0s - 2.0s] Chunk 2\n- 午餐"
        self.p.summary = "舊摘要\n\n---\n" + details
        tracks = self.p.active.copy()
        compose = self.mock("core.summarizer.compose", ("新摘要", []))
        settings = replace(self.options, model="two", prompt="列出餐點", summarize=False)
        self.p.run("", "small", settings, Mock(), self.warn, "integrate")
        parts, system, _, _, model, *_ = compose.call_args.args
        self.assertEqual(len(parts), 2)
        self.assertNotIn("舊摘要", str(parts))
        self.assertIn("列出餐點", system)
        self.assertEqual(model, "two")
        self.assertEqual(self.p.summary, "# 📝 全片摘要\n\n新摘要\n\n---\n" + details)
        self.assertEqual(tracks, self.p.active)
        self.summary.assert_called_once()
        self.whisper.assert_called_once()
        previous = self.p.summary
        compose.side_effect = ValueError("整合失敗")
        with self.assertRaisesRegex(ValueError, "整合失敗"):
            self.p.run("", "small", settings, Mock(), self.warn, "integrate")
        self.assertEqual(previous, self.p.summary)

    def test_integrate_requires_saved_sections(self):
        self.run_pipeline()
        with self.assertRaisesRegex(ValueError, "重做整個筆記"):
            self.p.run("", "small", self.options, Mock(), self.warn, "integrate")
        self.assertEqual(self.p.summary, "notes")
        self.p.run("", "small", self.options, Mock(), self.warn, "summary")
        self.assertEqual(self.summary.call_count, 2)

    def test_languages_and_timing(self):
        self.segments[0]["text"] = "国の科学と身体"
        for script in ["日文", "英文", "繁體中文", "簡體中文", "日文"]:
            self.run_pipeline(script=script)
        self.assertIn("国の科学と身体", self.p.text("raw"))
        self.assertEqual(
            [call.kwargs["language"] for call in self.whisper.call_args_list],
            ["ja", "en", None],
        )
        self.download.assert_called_once()
        log = self.p.timing.read_text(encoding="utf8")
        self.assertNotIn(self.url, log)
        rows = [json.loads(line) for line in log.splitlines()]
        self.assertEqual(rows[-1]["step"], "總計")
        self.assertEqual(rows[-1]["status"], "完成")
        self.assertTrue(
            any(row["step"] == "Whisper 轉錄" and row["status"] == "快取" for row in rows)
        )
        for row in rows:
            if row["status"] != "開始":
                self.assertGreaterEqual(row["seconds"], 0)
                self.assertIn("start", row)
                self.assertIn("end", row)

    def test_failed_timing(self):
        self.whisper.side_effect = ValueError("failed")
        with self.assertRaises(ValueError):
            self.run_pipeline()
        rows = [json.loads(line) for line in self.p.timing.read_text(encoding="utf8").splitlines()]
        self.assertEqual(
            [row["step"] for row in rows if row["status"] == "失敗"],
            ["Whisper 轉錄", "總計"],
        )

    def test_tracks_and_srt(self):
        self.run_pipeline()
        self.assertIn("必點項目", self.p.text("corrected"))
        for name in ("raw", "corrected", "translated"):
            track = self.p.active[name]
            original = track.read()
            track.edit(original.replace("第二集", "新內容"))
            track.edit(track.read(), "undo")
            self.assertEqual(track.read(), original)
            track.edit(track.read(), "redo")
            srt = Path(track.export()).read_text(encoding="utf-8-sig")
            self.assertIn("新內容", srt)
            self.assertEqual(srt.count("-->"), 3)
            self.assertIn("00:00:00,704 --> 00:00:03,201", srt)
            self.assertNotIn(
                "新內容",
                track.temp.with_name(name + ".original.json").read_text(encoding="utf8"),
            )
            self.assertEqual(
                [
                    json.loads(line)["action"]
                    for line in track.log.read_text(encoding="utf8").splitlines()
                ],
                ["edit", "undo", "redo"],
            )
            with self.assertRaises(ValueError):
                track.edit("合併成一行")
        self.assertEqual(timestamp(3599.9999), "01:00:00,000")

    def test_cache(self):
        self.run_pipeline(target="")
        self.run_pipeline(prompt="改成清單", target="")
        self.assertEqual(self.summary.call_count, 2)
        self.run_pipeline(prompt="改成清單")
        self.assertEqual(self.summary.call_count, 2)
        self.assertEqual(self.correct.call_count, 1)
        self.assertEqual(self.translate.call_count, 3)
        self.run_pipeline(role="電子工程師")
        self.run_pipeline(model="two")
        self.assertEqual(self.correct.call_count, 3)
        self.download.assert_called_once()
        self.wav.assert_called_once()
        self.whisper.assert_called_once()

    def test_manual_edits(self):
        self.run_pipeline()
        raw = self.p.active["raw"]
        raw.edit(raw.read().replace("第二集", "第三集"))
        corrected = self.p.active["corrected"]
        corrected.edit(corrected.read().replace("第二集", "第四集"))
        self.p.downstream(Mock(), self.warn)
        self.assertIn("第四集", self.p.text("translated"))
        self.assertEqual(self.summary.call_args.args[0][0]["text"], "第四集")
        self.assertEqual(self.correct.call_count, 1)
        self.run_pipeline()
        self.assertIn("第三集", self.p.text("corrected"))
        self.whisper.assert_called_once()

    def test_offline_and_script(self):
        self.models.return_value = []
        self.run_pipeline()
        self.warn.assert_called_with(OFFLINE)
        self.assertIn("必點", self.p.text("raw"))
        self.run_pipeline(script="簡體中文")
        self.assertIn("必点", self.p.text("raw"))
        self.whisper.assert_called_once()
        for node in (self.correct, self.summary, self.translate):
            node.assert_not_called()

    def test_switches(self):
        self.run_pipeline(correct=False, summarize=False)
        self.assertIn("必點向目", self.p.text("translated"))
        self.correct.assert_not_called()
        self.summary.assert_not_called()

    def test_constraints(self):
        for rejected in ("今天很好", "項目。", "項", "音樂", None):
            self.assertEqual(validate_correction("向目", rejected), "向目")
        self.assertEqual(validate_correction("向目", "項目"), "項目")

    def test_retry_after_error_and_model_loss(self):
        self.translate.side_effect = ValueError("bad model response")
        self.run_pipeline()
        self.assertFalse(self.p.text("translated"))
        self.translate.side_effect = lambda text, *args: "ok"
        self.run_pipeline()
        self.assertEqual(self.translate.call_count, 4)
        self.assertEqual(self.correct.call_count, 1)
        self.models.return_value = []
        self.run_pipeline()
        self.warn.assert_called_with(OFFLINE)
        self.assertFalse(self.p.summary)
        self.whisper.assert_called_once()

    def test_batch_count_and_timeline(self):
        self.segments[:] = [
            {"id": i + 1, "start": i * 2, "end": i * 2 + 2, "text": f"第{i}段向目"}
            for i in range(45)
        ]
        self.run_pipeline(target="")
        self.assertEqual(self.correct.call_count, 4)
        tracks = self.p.active
        self.assertEqual(tracks["corrected"].times, tracks["raw"].times)
        self.assertEqual(len(tracks["corrected"].times), 45)
        self.assertIn("第44段項目", tracks["corrected"].read())

    def test_invalid_batch_preserves_prior_work_and_notes(self):
        self.segments.extend(
            {"id": i + 1, "start": i * 2, "end": i * 2 + 2, "text": "測試"} for i in range(3, 15)
        )
        self.correct.side_effect = [
            {str(i): "早餐店的必點項目" if i == 2 else "" for i in range(1, 13)},
            ValueError("empty"),
            ValueError("bad JSON"),
        ]
        self.run_pipeline()
        self.assertIn("必點項目", self.p.text("corrected"))
        self.assertEqual(self.p.active["corrected"].segments()[-1]["text"], "測試")
        self.warn.assert_called_once()
        self.summary.assert_called_once()


class ClientTest(unittest.TestCase):
    @patch("requests.post")
    def test_gemma_empty_content_retry(self, post):
        from core.corrector import correct_batch

        post.return_value.json.side_effect = [
            {"message": {"content": "", "thinking": "ignore"}, "done_reason": "length"},
            {"message": {"content": '{"2":"項目","1":""}'}},
        ]
        warn = Mock()
        result = correct_batch({"1": "第二集", "2": "向目"}, "gemma4:e2b", "", "", warn)
        self.assertEqual(result, {"1": "第二集", "2": "項目"})
        warn.assert_not_called()
        first, second = [call.kwargs["json"] for call in post.call_args_list]
        self.assertIs(first["think"], False)
        self.assertEqual(first["format"]["required"], ["1", "2"])
        self.assertEqual(second["format"], "json")

    @patch("requests.post")
    def test_ollama_payloads(self, post):
        from core.corrector import correct_chunk
        from core.pipeline import notes, translate

        response = post.return_value.json
        response.side_effect = [
            {"message": {"content": text}}
            for text in (
                '{"corrected_text":"項目"}',
                '{"translation":"Item"}',
                '{"summary_points":["項目"],"keywords":["詞"]}',
                "摘要",
            )
        ]
        cue = {
            "id": 1,
            "chunk_id": 1,
            "text": "向目",
            "start": 0,
            "end": 1,
            "duration": 1,
        }
        self.assertEqual(correct_chunk(cue)["corrected_text"], "項目")
        self.assertEqual(translate("項目", "model", "英文"), "Item")
        self.assertIn("摘要", notes([cue], Settings(model="model", prompt="教學重點")))
        messages = [call.kwargs["json"]["messages"] for call in post.call_args_list]
        self.assertIn("不得增刪", messages[0][0]["content"])
        self.assertIn("英文", messages[1][1]["content"])
        for message in messages[2:]:
            self.assertIn("教學重點", message[0]["content"])
