"""Cityscapes single-image evaluation should not require sequence frames."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'manydepth'))
from manydepth.datasets.cityscapes_evaldataset import CityscapesEvalDataset


class CityscapesEvaluationDataTests(unittest.TestCase):
    city = 'leverkusen'
    frame = 'leverkusen_000039_000019'

    def prepare(self, root, layout='camera', frames=(0,)):
        image = root/'leftImg8bit/test'/self.city/(self.frame+'_leftImg8bit.png')
        image.parent.mkdir(parents=True)
        Image.new('RGB', (64, 32), (10, 20, 30)).save(image)
        camera = root/layout/'test'/self.city/(self.frame+'_camera.json')
        camera.parent.mkdir(parents=True)
        camera.write_text(json.dumps({'intrinsic': {'fx': 1000., 'fy': 1001., 'u0': 1024., 'v0': 512.}}))
        return CityscapesEvalDataset(str(root), [self.city+' '+self.frame], 28, 56,
                                    list(frames), 4, is_train=False)

    def test_single_frame_uses_official_camera_layout_without_sequence_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = self.prepare(root)
            self.assertFalse((root/'leftImg8bit_sequence').exists())
            self.assertEqual(data.get_color(self.city, self.frame, None, False).size, (64, 24))
            sample = data[0]
            image = sample[('color_aug_norm', 0, 0)]
            self.assertEqual(tuple(image.shape), (3, 28, 56))
            expected = (torch.tensor([10., 20., 30.])/255-torch.tensor([.485, .456, .406]))/torch.tensor([.229, .224, .225])
            torch.testing.assert_close(image[:, 0, 0], expected)
            self.assertFalse(any(isinstance(k, tuple) and k[0].startswith('color') and k[1]==-1 for k in sample))

    def test_legacy_nested_camera_layout_preserves_intrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self.prepare(Path(tmp), layout='camera_trainvaltest/camera')
            k = data.load_intrinsics(self.city, self.frame)
            np.testing.assert_allclose(k[0, :3], [1000/2048, 0., .5])
            np.testing.assert_allclose(k[1, :3], [0., 1001/768, 512/768])
            self.assertEqual(tuple(data[0][('color', 0, 0)].shape), (3, 28, 56))

    def test_requested_previous_frame_still_uses_the_sequence_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);data = self.prepare(root, frames=(0, -1))
            previous = root/'leftImg8bit_sequence/test'/self.city/'leverkusen_000039_000017_leftImg8bit.png'
            previous.parent.mkdir(parents=True)
            Image.new('RGB', (64, 32), (40, 50, 60)).save(previous)
            sample = data[0]
            self.assertEqual(tuple(sample[('color', -1, 0)].shape), (3, 28, 56))
            self.assertGreater(float(sample[('color', -1, 0)].mean()), float(sample[('color', 0, 0)].mean()))


if __name__ == '__main__':
    unittest.main()
