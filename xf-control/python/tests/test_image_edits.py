import base64
import io
import threading
import unittest
from unittest.mock import Mock

from PIL import Image
from xf_adapter.inference_handlers import dispatch_real_inference


def png(pixel):
    buf = io.BytesIO()
    Image.new("RGBA", (2, 2), pixel).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class EditTests(unittest.TestCase):
    def test_uploaded_files_and_count_win(self):
        for name, mode in [("Qwen-Image-2.1-Turbo", "RGBA"),
                           ("MING-Image-0.1-Design", "RGBA"), ("other", "RGB")]:
            for masked in (False, True):
                with self.subTest(name=name, masked=masked):
                    model = Mock(spec=["image_to_image", "inpainting"])
                    image = png((1, 2, 3, 0))
                    params = dict(model_name=name, images_base64=[image, png((4, 5, 6, 255))],
                                  mask_base64=image if masked else None, n=2,
                                  kwargs=dict(image=0, mask_image=0, reference_images=0,
                                              num_images_per_prompt=9, n=10, negative_prompt="neg",
                                              use_lightning=False))
                    dispatch_real_inference(model, "image_edits", params, threading.Event(),
                                            lambda _: None, lambda _: None)
                    call = model.inpainting if masked else model.image_to_image
                    args = call.call_args.kwargs
                    self.assertEqual(args["image"].mode, mode)
                    self.assertEqual(args["image"].getpixel((0, 0)),
                                     (1, 2, 3, 0) if mode == "RGBA" else (255, 255, 255))
                    self.assertEqual(args["reference_images"][0].getpixel((0, 0))[:3], (4, 5, 6))
                    self.assertEqual("mask_image" in args, masked)
                    self.assertNotIn("num_images_per_prompt", args)
                    self.assertEqual(args["n"], 2)
                    self.assertEqual(args["negative_prompt"], "neg")
                    self.assertIs(args["use_lightning"], False)
