# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from transformers.models.cohere_asr.processing_cohere_asr import CohereAsrProcessor
from transformers.testing_utils import require_torch


@require_torch
class CohereAsrProcessorTest(unittest.TestCase):
    def test_reassemble_valid_rows(self):
        texts = [" second ", " direct ", "", " first ", "   "]
        audio_chunk_index = [(1, 1), (0, None), (2, 1), (1, 0), (2, 0)]

        result = CohereAsrProcessor._reassemble_chunk_texts(texts, audio_chunk_index)

        self.assertEqual(result, [" direct ", " first second", ""])
        self.assertEqual(CohereAsrProcessor._reassemble_chunk_texts([" single "], [(0, 0)]), [" single"])

    def test_reassemble_without_separator(self):
        result = CohereAsrProcessor._reassemble_chunk_texts(
            ["本", "日"],
            [(0, 1), (0, 0)],
            separator="",
        )

        self.assertEqual(result, ["日本"])

    def test_reassemble_empty_inputs_and_chunks(self):
        self.assertEqual(CohereAsrProcessor._reassemble_chunk_texts([], []), [])
        self.assertEqual(
            CohereAsrProcessor._reassemble_chunk_texts(["", "   "], [(0, 0), (0, 1)]),
            [""],
        )

    def test_reassemble_rejects_length_mismatch(self):
        invalid_inputs = [
            (["only one"], [(0, None), (1, None)]),
            (["first", "extra"], [(0, None)]),
        ]

        for texts, audio_chunk_index in invalid_inputs:
            with self.subTest(texts=texts, audio_chunk_index=audio_chunk_index):
                with self.assertRaisesRegex(ValueError, "must have the same length"):
                    CohereAsrProcessor._reassemble_chunk_texts(texts, audio_chunk_index)

    def test_reassemble_rejects_invalid_metadata(self):
        invalid_inputs = [
            ([(0,)], "must be a.*pair"),
            ([(0, None, 1)], "must be a.*pair"),
            ([(-1, None)], "sample_idx.*non-negative integer"),
            ([(False, None)], "sample_idx.*non-negative integer"),
            ([("0", None)], "sample_idx.*non-negative integer"),
            ([(0, -1)], "chunk_idx.*non-negative integer"),
            ([(0, False)], "chunk_idx.*non-negative integer"),
            ([(0, "0")], "chunk_idx.*non-negative integer"),
        ]

        for audio_chunk_index, message in invalid_inputs:
            with self.subTest(audio_chunk_index=audio_chunk_index):
                with self.assertRaisesRegex(ValueError, message):
                    CohereAsrProcessor._reassemble_chunk_texts(["text"], audio_chunk_index)

    def test_reassemble_rejects_duplicate_and_mixed_rows(self):
        invalid_inputs = [
            (["first", "second"], [(0, None), (0, None)], "Duplicate unchunked"),
            (["direct", "chunk"], [(0, None), (0, 0)], "both chunked and unchunked"),
            (["chunk", "direct"], [(0, 0), (0, None)], "both chunked and unchunked"),
            (["first", "duplicate"], [(0, 0), (0, 0)], "Duplicate chunk index"),
        ]

        for texts, audio_chunk_index, message in invalid_inputs:
            with self.subTest(audio_chunk_index=audio_chunk_index):
                with self.assertRaisesRegex(ValueError, message):
                    CohereAsrProcessor._reassemble_chunk_texts(texts, audio_chunk_index)

    def test_reassemble_rejects_noncontiguous_indices(self):
        invalid_inputs = [
            (["sample one"], [(1, None)], "Sample indices.*contiguous"),
            (["zero", "two"], [(0, None), (2, None)], "Sample indices.*contiguous"),
            (["sparse"], [(10**12, None)], "Sample indices.*contiguous"),
            (["chunk one"], [(0, 1)], "Chunk indices.*contiguous"),
            (["zero", "two"], [(0, 0), (0, 2)], "Chunk indices.*contiguous"),
            (["sparse"], [(0, 10**12)], "Chunk indices.*contiguous"),
        ]

        for texts, audio_chunk_index, message in invalid_inputs:
            with self.subTest(audio_chunk_index=audio_chunk_index):
                with self.assertRaisesRegex(ValueError, message):
                    CohereAsrProcessor._reassemble_chunk_texts(texts, audio_chunk_index)
