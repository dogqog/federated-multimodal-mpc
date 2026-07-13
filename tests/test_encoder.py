"""
测试 CLIP 特征提取器。
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from PIL import Image

from src.data.clip_encoder import CLIPFeatureExtractor


@pytest.fixture(scope="module")
def encoder():
    """使用较小的 CLIP 模型进行测试"""
    return CLIPFeatureExtractor(device="cpu")


def create_dummy_image(size=(224, 224)):
    """创建虚拟 RGB 图像用于测试"""
    return Image.fromarray(np.random.randint(0, 255, (*size, 3), dtype=np.uint8))


class TestCLIPEncoder:
    def test_encode_image_shape(self, encoder):
        img = create_dummy_image()
        emb = encoder.encode_image(img)
        assert emb.shape == (512,), f"Expected (512,), got {emb.shape}"

    def test_encode_text_shape(self, encoder):
        text = "A photo of pizza"
        emb = encoder.encode_text(text)
        assert emb.shape == (512,), f"Expected (512,), got {emb.shape}"

    def test_encode_multimodal_shape(self, encoder):
        img = create_dummy_image()
        text = "A photo of pizza"
        emb = encoder.encode_multimodal(img, text)
        assert emb.shape == (1024,), f"Expected (1024,), got {emb.shape}"

    def test_batch_encode(self, encoder):
        images = [create_dummy_image() for _ in range(4)]
        texts = [f"photo {i}" for i in range(4)]
        embs = encoder.encode_multimodal(images, texts)
        assert embs.shape == (4, 1024), f"Expected (4, 1024), got {embs.shape}"
